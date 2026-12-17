//===-- ThreadSanitizer.cpp - race detector -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of ThreadSanitizer, a race detector.
//
// The tool is under development, for the details about previous versions see
// http://code.google.com/p/data-race-test
//
// The instrumentation phase is quite simple:
//   - Insert calls to run-time library before every memory access.
//      - Optimizations may apply to avoid instrumenting some of the accesses.
//   - Insert calls at function entry/exit.
// The rest is handled by the run-time library.
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Instrumentation/ThreadSanitizer.h"
#include "InstrumentationOptions.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CaptureTracking.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/ProfileData/InstrProf.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/EscapeEnumerator.h"
#include "llvm/Transforms/Utils/Instrumentation.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

using namespace llvm;

#define DEBUG_TYPE "tsan"

STATISTIC(NumInstrumentedReads, "Number of instrumented reads");
STATISTIC(NumInstrumentedWrites, "Number of instrumented writes");
STATISTIC(NumOmittedReadsBeforeWrite,
          "Number of reads ignored due to following writes");
STATISTIC(NumAccessesWithBadSize, "Number of accesses with bad size");
STATISTIC(NumInstrumentedVtableWrites, "Number of vtable ptr writes");
STATISTIC(NumInstrumentedVtableReads, "Number of vtable ptr reads");
STATISTIC(NumOmittedReadsFromConstantGlobals,
          "Number of reads from constant globals");
STATISTIC(NumOmittedReadsFromVtable, "Number of vtable reads");
STATISTIC(NumOmittedNonCaptured, "Number of accesses ignored due to capturing");
STATISTIC(NumOmittedReadsByDominance,
          "Number of reads ignored due to dominance");
STATISTIC(NumDominanceAccessLimit,
          "Number of accesses whose dominance search hit the step limit");
STATISTIC(NumDominanceFunctionLimit,
          "Number of functions whose dominance analysis hit the step limit");
STATISTIC(MaxDominanceFunctionSteps,
          "Largest number of dominance analysis steps used by one function");

const char kTsanModuleCtorName[] = "tsan.module_ctor";
const char kTsanInitName[] = "__tsan_init";

namespace {

/// ThreadSanitizer: instrument the code in module to find races.
///
/// Instantiating ThreadSanitizer inserts the tsan runtime library API function
/// declarations into the module if they don't exist already. Instantiating
/// ensures the __tsan_init function is in the list of global constructors for
/// the module.
struct ThreadSanitizer {
  ThreadSanitizer(const InstrumentationOptions &Opts,
                  FunctionAnalysisManager *FAM)
      : Opts(Opts), FAM(FAM) {
    // Check options and warn user.
    if (Opts.tsan_instrument_read_before_write &&
        Opts.tsan_compound_read_before_write) {
      errs()
          << "warning: Option -tsan-compound-read-before-write has no effect "
             "when -tsan-instrument-read-before-write is set.\n";
    }
  }

  bool sanitizeFunction(Function &F, const TargetLibraryInfo &TLI);

private:
  // Internal Instruction wrapper that contains more information about the
  // Instruction from prior analysis.
  struct InstructionInfo {
    // Instrumentation emitted for this instruction is for a compounded set of
    // read and write operations in the same basic block.
    static constexpr unsigned kCompoundRW = (1U << 0);

    explicit InstructionInfo(Instruction *Inst) : Inst(Inst) {}

    Instruction *Inst;
    unsigned Flags = 0;
  };

  friend class DominanceBasedElimination;

  void initialize(Module &M, const TargetLibraryInfo &TLI);
  bool instrumentLoadOrStore(const InstructionInfo &II, const DataLayout &DL);
  bool instrumentAtomic(Instruction *I, const DataLayout &DL);
  bool instrumentMemIntrinsic(Instruction *I);
  void chooseInstructionsToInstrument(SmallVectorImpl<Instruction *> &Local,
                                      SmallVectorImpl<InstructionInfo> &All,
                                      const DataLayout &DL);
  bool addrPointsToConstantData(Value *Addr);
  int getMemoryAccessFuncIndex(Type *OrigTy, Value *Addr, const DataLayout &DL);
  void InsertRuntimeIgnores(Function &F);

  const InstrumentationOptions &Opts;
  /// Non-null exactly when dominance-based elimination may run on this
  /// function.
  FunctionAnalysisManager *FAM;

  Type *IntptrTy;
  FunctionCallee TsanFuncEntry;
  FunctionCallee TsanFuncExit;
  FunctionCallee TsanIgnoreBegin;
  FunctionCallee TsanIgnoreEnd;
  // Accesses sizes are powers of two: 1, 2, 4, 8, 16.
  static const size_t kNumberOfAccessSizes = 5;
  FunctionCallee TsanRead[kNumberOfAccessSizes];
  FunctionCallee TsanWrite[kNumberOfAccessSizes];
  FunctionCallee TsanUnalignedRead[kNumberOfAccessSizes];
  FunctionCallee TsanUnalignedWrite[kNumberOfAccessSizes];
  FunctionCallee TsanVolatileRead[kNumberOfAccessSizes];
  FunctionCallee TsanVolatileWrite[kNumberOfAccessSizes];
  FunctionCallee TsanUnalignedVolatileRead[kNumberOfAccessSizes];
  FunctionCallee TsanUnalignedVolatileWrite[kNumberOfAccessSizes];
  FunctionCallee TsanCompoundRW[kNumberOfAccessSizes];
  FunctionCallee TsanUnalignedCompoundRW[kNumberOfAccessSizes];
  FunctionCallee TsanAtomicLoad[kNumberOfAccessSizes];
  FunctionCallee TsanAtomicStore[kNumberOfAccessSizes];
  FunctionCallee TsanAtomicRMW[AtomicRMWInst::LAST_BINOP + 1]
                              [kNumberOfAccessSizes];
  FunctionCallee TsanAtomicCAS[kNumberOfAccessSizes];
  FunctionCallee TsanAtomicThreadFence;
  FunctionCallee TsanAtomicSignalFence;
  FunctionCallee TsanVptrUpdate;
  FunctionCallee TsanVptrLoad;
  FunctionCallee MemmoveFn, MemcpyFn, MemsetFn;
};

void insertModuleCtor(Module &M) {
  getOrCreateSanitizerCtorAndInitFunctions(
      M, kTsanModuleCtorName, kTsanInitName, /*InitArgTypes=*/{},
      /*InitArgs=*/{},
      // This callback is invoked when the functions are created the first
      // time. Hook them into the global ctors list in that case:
      [&](Function *Ctor, FunctionCallee) { appendToGlobalCtors(M, Ctor, 0); });
}
}  // namespace

PreservedAnalyses ThreadSanitizerPass::run(Function &F,
                                           FunctionAnalysisManager &FAM) {
  const InstrumentationOptions &Opts = getInstrumentationOptions(F);
  bool UseDominance = false;

  // Dominance-based elimination only drops accesses that would otherwise be
  // instrumented, so neither it nor its analyses run when none are. It also
  // relies on the happens-before runtime in compiler-rt, which has no
  // __tsan_read_write* or __tsan_volatile_* entry points; the options that
  // emit them imply another runtime. The kernel's KCSAN passes both, and
  // samples accesses with watchpoints instead of tracking happens-before, so
  // a dominating access does not cover a later one there.
  if (Opts.tsan_omit_by_dominance && Opts.tsan_instrument_memory_accesses &&
      !Opts.tsan_compound_read_before_write &&
      !Opts.tsan_distinguish_volatile &&
      F.hasFnAttribute(Attribute::SanitizeThread) &&
      !F.hasFnAttribute(Attribute::Naked) &&
      !F.hasFnAttribute(Attribute::DisableSanitizerInstrumentation))
    UseDominance = true;

  ThreadSanitizer TSan(Opts, UseDominance ? &FAM : nullptr);
  if (TSan.sanitizeFunction(F, FAM.getResult<TargetLibraryAnalysis>(F)))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}

PreservedAnalyses ModuleThreadSanitizerPass::run(Module &M,
                                                 ModuleAnalysisManager &MAM) {
  // Return early if nosanitize_thread module flag is present for the module.
  if (checkIfAlreadyInstrumented(M, "nosanitize_thread"))
    return PreservedAnalyses::all();
  insertModuleCtor(M);
  return PreservedAnalyses::none();
}
void ThreadSanitizer::initialize(Module &M, const TargetLibraryInfo &TLI) {
  const DataLayout &DL = M.getDataLayout();
  LLVMContext &Ctx = M.getContext();
  IntptrTy = DL.getIntPtrType(Ctx);

  IRBuilder<> IRB(M);
  AttributeList Attr;
  Attr = Attr.addFnAttribute(Ctx, Attribute::NoUnwind);
  // Initialize the callbacks.
  TsanFuncEntry = M.getOrInsertFunction("__tsan_func_entry", Attr,
                                        IRB.getVoidTy(), IRB.getPtrTy());
  TsanFuncExit =
      M.getOrInsertFunction("__tsan_func_exit", Attr, IRB.getVoidTy());
  TsanIgnoreBegin = M.getOrInsertFunction("__tsan_ignore_thread_begin", Attr,
                                          IRB.getVoidTy());
  TsanIgnoreEnd =
      M.getOrInsertFunction("__tsan_ignore_thread_end", Attr, IRB.getVoidTy());
  IntegerType *OrdTy = IRB.getInt32Ty();
  for (size_t i = 0; i < kNumberOfAccessSizes; ++i) {
    const unsigned ByteSize = 1U << i;
    const unsigned BitSize = ByteSize * 8;
    std::string ByteSizeStr = utostr(ByteSize);
    std::string BitSizeStr = utostr(BitSize);
    SmallString<32> ReadName("__tsan_read" + ByteSizeStr);
    TsanRead[i] = M.getOrInsertFunction(ReadName, Attr, IRB.getVoidTy(),
                                        IRB.getPtrTy());

    SmallString<32> WriteName("__tsan_write" + ByteSizeStr);
    TsanWrite[i] = M.getOrInsertFunction(WriteName, Attr, IRB.getVoidTy(),
                                         IRB.getPtrTy());

    SmallString<64> UnalignedReadName("__tsan_unaligned_read" + ByteSizeStr);
    TsanUnalignedRead[i] = M.getOrInsertFunction(
        UnalignedReadName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    SmallString<64> UnalignedWriteName("__tsan_unaligned_write" + ByteSizeStr);
    TsanUnalignedWrite[i] = M.getOrInsertFunction(
        UnalignedWriteName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    SmallString<64> VolatileReadName("__tsan_volatile_read" + ByteSizeStr);
    TsanVolatileRead[i] = M.getOrInsertFunction(
        VolatileReadName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    SmallString<64> VolatileWriteName("__tsan_volatile_write" + ByteSizeStr);
    TsanVolatileWrite[i] = M.getOrInsertFunction(
        VolatileWriteName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    SmallString<64> UnalignedVolatileReadName("__tsan_unaligned_volatile_read" +
                                              ByteSizeStr);
    TsanUnalignedVolatileRead[i] = M.getOrInsertFunction(
        UnalignedVolatileReadName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    SmallString<64> UnalignedVolatileWriteName(
        "__tsan_unaligned_volatile_write" + ByteSizeStr);
    TsanUnalignedVolatileWrite[i] = M.getOrInsertFunction(
        UnalignedVolatileWriteName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    SmallString<64> CompoundRWName("__tsan_read_write" + ByteSizeStr);
    TsanCompoundRW[i] = M.getOrInsertFunction(
        CompoundRWName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    SmallString<64> UnalignedCompoundRWName("__tsan_unaligned_read_write" +
                                            ByteSizeStr);
    TsanUnalignedCompoundRW[i] = M.getOrInsertFunction(
        UnalignedCompoundRWName, Attr, IRB.getVoidTy(), IRB.getPtrTy());

    Type *Ty = Type::getIntNTy(Ctx, BitSize);
    Type *PtrTy = PointerType::get(Ctx, 0);
    SmallString<32> AtomicLoadName("__tsan_atomic" + BitSizeStr + "_load");
    TsanAtomicLoad[i] =
        M.getOrInsertFunction(AtomicLoadName,
                              TLI.getAttrList(&Ctx, {1}, /*Signed=*/true,
                                              /*Ret=*/BitSize <= 32, Attr),
                              Ty, PtrTy, OrdTy);

    // Args of type Ty need extension only when BitSize is 32 or less.
    using Idxs = std::vector<unsigned>;
    Idxs Idxs2Or12   ((BitSize <= 32) ? Idxs({1, 2})       : Idxs({2}));
    Idxs Idxs34Or1234((BitSize <= 32) ? Idxs({1, 2, 3, 4}) : Idxs({3, 4}));
    SmallString<32> AtomicStoreName("__tsan_atomic" + BitSizeStr + "_store");
    TsanAtomicStore[i] = M.getOrInsertFunction(
        AtomicStoreName,
        TLI.getAttrList(&Ctx, Idxs2Or12, /*Signed=*/true, /*Ret=*/false, Attr),
        IRB.getVoidTy(), PtrTy, Ty, OrdTy);

    for (unsigned Op = AtomicRMWInst::FIRST_BINOP;
         Op <= AtomicRMWInst::LAST_BINOP; ++Op) {
      TsanAtomicRMW[Op][i] = nullptr;
      const char *NamePart = nullptr;
      if (Op == AtomicRMWInst::Xchg)
        NamePart = "_exchange";
      else if (Op == AtomicRMWInst::Add)
        NamePart = "_fetch_add";
      else if (Op == AtomicRMWInst::Sub)
        NamePart = "_fetch_sub";
      else if (Op == AtomicRMWInst::And)
        NamePart = "_fetch_and";
      else if (Op == AtomicRMWInst::Or)
        NamePart = "_fetch_or";
      else if (Op == AtomicRMWInst::Xor)
        NamePart = "_fetch_xor";
      else if (Op == AtomicRMWInst::Nand)
        NamePart = "_fetch_nand";
      else
        continue;
      SmallString<32> RMWName("__tsan_atomic" + itostr(BitSize) + NamePart);
      TsanAtomicRMW[Op][i] = M.getOrInsertFunction(
          RMWName,
          TLI.getAttrList(&Ctx, Idxs2Or12, /*Signed=*/true,
                          /*Ret=*/BitSize <= 32, Attr),
          Ty, PtrTy, Ty, OrdTy);
    }

    SmallString<32> AtomicCASName("__tsan_atomic" + BitSizeStr +
                                  "_compare_exchange_val");
    TsanAtomicCAS[i] = M.getOrInsertFunction(
        AtomicCASName,
        TLI.getAttrList(&Ctx, Idxs34Or1234, /*Signed=*/true,
                        /*Ret=*/BitSize <= 32, Attr),
        Ty, PtrTy, Ty, Ty, OrdTy, OrdTy);
  }
  TsanVptrUpdate =
      M.getOrInsertFunction("__tsan_vptr_update", Attr, IRB.getVoidTy(),
                            IRB.getPtrTy(), IRB.getPtrTy());
  TsanVptrLoad = M.getOrInsertFunction("__tsan_vptr_read", Attr,
                                       IRB.getVoidTy(), IRB.getPtrTy());
  TsanAtomicThreadFence = M.getOrInsertFunction(
      "__tsan_atomic_thread_fence",
      TLI.getAttrList(&Ctx, {0}, /*Signed=*/true, /*Ret=*/false, Attr),
      IRB.getVoidTy(), OrdTy);

  TsanAtomicSignalFence = M.getOrInsertFunction(
      "__tsan_atomic_signal_fence",
      TLI.getAttrList(&Ctx, {0}, /*Signed=*/true, /*Ret=*/false, Attr),
      IRB.getVoidTy(), OrdTy);

  MemmoveFn =
      M.getOrInsertFunction("__tsan_memmove", Attr, IRB.getPtrTy(),
                            IRB.getPtrTy(), IRB.getPtrTy(), IntptrTy);
  MemcpyFn =
      M.getOrInsertFunction("__tsan_memcpy", Attr, IRB.getPtrTy(),
                            IRB.getPtrTy(), IRB.getPtrTy(), IntptrTy);
  MemsetFn = M.getOrInsertFunction(
      "__tsan_memset",
      TLI.getAttrList(&Ctx, {1}, /*Signed=*/true, /*Ret=*/false, Attr),
      IRB.getPtrTy(), IRB.getPtrTy(), IRB.getInt32Ty(), IntptrTy);
}

static bool isVtableAccess(const Instruction *I) {
  if (MDNode *Tag = I->getMetadata(LLVMContext::MD_tbaa))
    return Tag->isTBAAVtableAccess();
  return false;
}

// Do not instrument known races/"benign races" that come from compiler
// instrumentation. The user has no way of suppressing them.
static bool shouldInstrumentReadWriteFromAddress(const Module *M, Value *Addr) {
  // Peel off GEPs and BitCasts.
  // Note: This also peels AddrspaceCasts, so this should not be used when
  // checking the address space below.
  Value *PeeledAddr = Addr->stripInBoundsOffsets();

  if (GlobalVariable *GV = dyn_cast<GlobalVariable>(PeeledAddr)) {
    if (GV->hasSection()) {
      StringRef SectionName = GV->getSection();
      // Check if the global is in the PGO counters section.
      auto OF = M->getTargetTriple().getObjectFormat();
      if (SectionName.ends_with(
              getInstrProfSectionName(IPSK_cnts, OF, /*AddSegmentInfo=*/false)))
        return false;
    }
  }

  // Do not instrument accesses from different address spaces; we cannot deal
  // with them.
  Type *PtrTy = cast<PointerType>(Addr->getType()->getScalarType());
  if (PtrTy->getPointerAddressSpace() != 0)
    return false;

  return true;
}

bool ThreadSanitizer::addrPointsToConstantData(Value *Addr) {
  // If this is a GEP, just analyze its pointer operand.
  if (GetElementPtrInst *GEP = dyn_cast<GetElementPtrInst>(Addr))
    Addr = GEP->getPointerOperand();

  if (GlobalVariable *GV = dyn_cast<GlobalVariable>(Addr)) {
    if (GV->isConstant()) {
      // Reads from constant globals can not race with any writes.
      NumOmittedReadsFromConstantGlobals++;
      return true;
    }
  } else if (LoadInst *L = dyn_cast<LoadInst>(Addr)) {
    if (isVtableAccess(L)) {
      // Reads from a vtable pointer can not race with any writes.
      NumOmittedReadsFromVtable++;
      return true;
    }
  }
  return false;
}

// Instrumenting some of the accesses may be proven redundant.
// Currently handled:
//  - read-before-write (within same BB, no calls between)
//  - not captured variables
//
// We do not handle some of the patterns that should not survive
// after the classic compiler optimizations.
// E.g. two reads from the same temp should be eliminated by CSE,
// two writes should be eliminated by DSE, etc.
//
// 'Local' is a vector of insns within the same BB (no calls between).
// 'All' is a vector of insns that will be instrumented.
void ThreadSanitizer::chooseInstructionsToInstrument(
    SmallVectorImpl<Instruction *> &Local,
    SmallVectorImpl<InstructionInfo> &All, const DataLayout &DL) {
  DenseMap<Value *, size_t> WriteTargets; // Map of addresses to index in All
  // Iterate from the end.
  for (Instruction *I : reverse(Local)) {
    const bool IsWrite = isa<StoreInst>(*I);
    Value *Addr = IsWrite ? cast<StoreInst>(I)->getPointerOperand()
                          : cast<LoadInst>(I)->getPointerOperand();

    if (!shouldInstrumentReadWriteFromAddress(I->getModule(), Addr))
      continue;

    if (!IsWrite) {
      const auto WriteEntry = WriteTargets.find(Addr);
      if (!Opts.tsan_instrument_read_before_write &&
          WriteEntry != WriteTargets.end()) {
        auto &WI = All[WriteEntry->second];
        // If we distinguish volatile accesses and if either the read or write
        // is volatile, do not omit any instrumentation.
        const bool AnyVolatile = Opts.tsan_distinguish_volatile &&
                                 (cast<LoadInst>(I)->isVolatile() ||
                                  cast<StoreInst>(WI.Inst)->isVolatile());
        if (!AnyVolatile) {
          // We will write to this temp, so no reason to analyze the read.
          // Mark the write instruction as compound.
          WI.Flags |= InstructionInfo::kCompoundRW;
          NumOmittedReadsBeforeWrite++;
          continue;
        }
      }

      if (addrPointsToConstantData(Addr)) {
        // Addr points to some constant data -- it can not race with any writes.
        continue;
      }
    }

    const AllocaInst *AI = findAllocaForValue(Addr);
    // Instead of Addr, we should check whether its base pointer is captured.
    if (AI && !PointerMayBeCaptured(AI, /*ReturnCaptures=*/true) &&
        Opts.tsan_omit_by_pointer_capturing) {
      // The variable is addressable but not captured, so it cannot be
      // referenced from a different thread and participate in a data race
      // (see llvm/Analysis/CaptureTracking.h for details).
      NumOmittedNonCaptured++;
      continue;
    }

    // Instrument this instruction.
    All.emplace_back(I);
    if (IsWrite) {
      // For read-before-write and compound instrumentation we only need one
      // write target, and we can override any previous entry if it exists.
      WriteTargets[Addr] = All.size() - 1;
    }
  }
  Local.clear();
}

static bool isTsanAtomic(const Instruction *I) {
  // TODO: Ask TTI whether synchronization scope is between threads.
  auto SSID = getAtomicSyncScopeID(I);
  if (!SSID)
    return false;
  if (isa<LoadInst>(I) || isa<StoreInst>(I))
    return *SSID != SyncScope::SingleThread;
  return true;
}

/// Returns the index into the per-size runtime function tables for an access
/// of type OrigTy, or -1 if accesses of that type are not instrumented.
static int getAccessSizeIndex(Type *OrigTy, const DataLayout &DL) {
  assert(OrigTy->isSized());
  if (OrigTy->isScalableTy()) {
    // FIXME: support vscale.
    return -1;
  }
  uint32_t SizeInBits = DL.getTypeStoreSizeInBits(OrigTy);
  if (SizeInBits != 8 && SizeInBits != 16 && SizeInBits != 32 &&
      SizeInBits != 64 && SizeInBits != 128)
    return -1;
  return llvm::countr_zero(SizeInBits / 8);
}

namespace {
/// Eliminates redundant TSan instrumentation using dominance analysis.
///
/// The check of a read B is omitted if a prior access A to the same location
/// covers it:
///   (1) A dominates B;
///   (2) A and B MustAlias, and A's size is at least B's;
///   (3) B is a read: a write keeps its check, since after a reported race
///       the runtime keeps no record of the reporting access;
///   (4) no instruction on any path from A to B may synchronize (see
///       isInstrSafe).
/// A must itself be checked against shadow memory (see canCover), and both A
/// and B must lie within one 8-byte shadow cell: the runtime checks a wider or
/// unaligned access cell by cell and stops at the first cell that reports.
///
/// Plain loads, stores and divisions are not synchronization here, although
/// they can raise a synchronous signal (SIGSEGV, SIGBUS, SIGFPE) whose handler
/// the runtime runs at once and which may synchronize. The read-before-write
/// rule of chooseInstructionsToInstrument makes the same assumption within a
/// block.
///
/// Cost. B looks only at candidates with the same underlying object in the
/// blocks that dominate it (see getCandidateKey). A candidate whose address
/// has the same root and the same scaled variable indices as B's is decided
/// by the constant offsets alone (see computeAddress); any other takes an
/// alias query, at most -tsan-omit-by-dominance-alias-query-limit per access.
/// Synchronization is counted per block once per function. The remaining work
/// is counted in steps: one per strictly dominating block visited, per
/// candidate tried, and per block and per CFG edge visited by the reachability
/// and path searches. The search for one access stops after
/// -tsan-omit-by-dominance-access-step-limit steps, and the elimination stops
/// for the rest of the function after
/// -tsan-omit-by-dominance-function-step-limit steps; an access whose search
/// stops keeps its instrumentation.
class DominanceBasedElimination {
  using InstructionInfo = ThreadSanitizer::InstructionInfo;

public:
  DominanceBasedElimination(const InstrumentationOptions &Opts,
                            SmallVectorImpl<InstructionInfo> &AllInstr,
                            DominatorTree &DT, AAResults &AA)
      : Opts(Opts), AllInstr(AllInstr), DT(DT), BAA(AA),
        FunctionSteps(Opts.tsan_omit_by_dominance_function_step_limit) {}

  void run();

private:
  /// Facts about one access in AllInstr, computed once per function.
  struct AccessInfo {
    /// Key that groups the access with its candidates (see getCandidateKey).
    const Value *Key = nullptr;
    /// Position of the access in its block.
    unsigned Pos = 0;
    /// Number of instructions before the access in its block that may
    /// synchronize.
    unsigned UnsafeBefore = 0;
    /// The access's address as AddrIds[AddrId] + AddrOffset, where the first
    /// term is the root pointer and the variable GEP indices with their
    /// scales (see computeAddress); 0 if not computed.
    unsigned AddrId = 0;
    APInt AddrOffset;
  };

  /// Returns true if the instruction cannot cause inter-thread synchronization.
  static bool isInstrSafe(const Instruction *Inst);

  /// Returns true if Inst will be instrumented with a call that checks shadow
  /// memory.
  static bool willBeChecked(const Instruction *Inst);

  /// Returns true if the IR claims that Inst lies within one 8-byte shadow
  /// cell: at most 8 bytes, aligned to its size.
  static bool isWithinOneCell(const Instruction *Inst);

  /// Returns true if Inst will be checked in a way that can cover a later
  /// access to the same location.
  static bool canCover(const Instruction *Inst);

  /// Computes AI.AddrId and AI.AddrOffset for the address Ptr.
  void computeAddress(const Value *Ptr, const DataLayout &DL, AccessInfo &AI);

  /// Fills NumUnsafe, Coverers, NumCoverers and Accesses.
  void computeFunctionInfo(Function &F);

  /// Takes one step from the access and the function limits. Returns false if
  /// either is spent.
  bool spend();

  /// Computes the set of blocks from which BB is reachable (BB included).
  /// Returns false if the step limit is reached first.
  bool computeCanReachEnd(const BasicBlock *BB,
                          SmallPtrSetImpl<const BasicBlock *> &CanReachEnd);

  /// Returns true if no synchronization exists on any CFG path from
  /// AllInstr[DomIdx] to AllInstr[CurrIdx]. Returns false if the step limit is
  /// reached.
  bool isPathClear(size_t DomIdx, size_t CurrIdx);

  /// Searches for an access that covers AllInstr[i]. Returns true if one is
  /// found.
  bool findCoveringAccess(size_t i, const SmallVectorImpl<bool> &ToRemove);

  const InstrumentationOptions &Opts;
  SmallVectorImpl<InstructionInfo> &AllInstr;
  DominatorTree &DT;
  BatchAAResults BAA;
  /// Number of instructions in each block that may synchronize.
  DenseMap<const BasicBlock *, unsigned> NumUnsafe;
  /// For each block, the indices into AllInstr of its accesses that can cover
  /// a later access, grouped by candidate key, in program order.
  DenseMap<const BasicBlock *,
           SmallDenseMap<const Value *, SmallVector<size_t, 2>, 4>>
      Coverers;
  /// Number of accesses in Coverers for each candidate key.
  DenseMap<const Value *, unsigned> NumCoverers;
  SmallVector<AccessInfo, 16> Accesses;
  /// Ids of the variable parts of addresses (see computeAddress), and the
  /// storage of their keys.
  BumpPtrAllocator KeyAlloc;
  DenseMap<ArrayRef<uint64_t>, unsigned> AddrIds;
  /// Steps left for the current access and for the function.
  unsigned AccessSteps = 0;
  unsigned FunctionSteps;
  bool AccessLimitHit = false;
  bool FunctionLimitHit = false;
};
} // namespace

bool DominanceBasedElimination::isInstrSafe(const Instruction *Inst) {
  // Atomics with inter-thread scope establish happens-before between threads
  // (e.g., a release store followed by an acquire load synchronizes the two
  // threads). Any such operation on the path from A to B would allow another
  // thread to "see" the state after A but before B, potentially racing with B
  // while A does not observe the race.
  if (isTsanAtomic(Inst))
    return false;

  // A call may synchronize, and even a nosync one may enter the runtime: the
  // runtime intercepts library functions that LLVM marks nosync (strlen,
  // strchr, ...), and an interceptor delivers pending signals on its way out,
  // to a handler that may synchronize. Intrinsics can become such calls too
  // (llvm.memcpy, llvm.modf, llvm.sincos). So only the intrinsics below, which
  // never become a call into the runtime or an intercepted function, are
  // safe; an invoke never is.
  if (const auto *CB = dyn_cast<CallBase>(Inst)) {
    const auto *II = dyn_cast<IntrinsicInst>(CB);
    if (!II)
      return false;
    if (isa<DbgInfoIntrinsic>(II))
      return true;
    switch (II->getIntrinsicID()) {
    case Intrinsic::abs:
    case Intrinsic::annotation:
    case Intrinsic::assume:
    case Intrinsic::bitreverse:
    case Intrinsic::bswap:
    case Intrinsic::copysign:
    case Intrinsic::ctlz:
    case Intrinsic::ctpop:
    case Intrinsic::cttz:
    case Intrinsic::donothing:
    case Intrinsic::experimental_noalias_scope_decl:
    case Intrinsic::fabs:
    case Intrinsic::fmuladd: // Never a call into the runtime.
    case Intrinsic::fshl:
    case Intrinsic::fshr:
    case Intrinsic::lifetime_end:
    case Intrinsic::lifetime_start:
    case Intrinsic::ptr_annotation:
    case Intrinsic::smax:
    case Intrinsic::smin:
    case Intrinsic::umax:
    case Intrinsic::umin:
    case Intrinsic::var_annotation:
      return true;
    default:
      return false;
    }
  }

  // Fences are handled by isTsanAtomic above. All remaining instructions
  // (arithmetic, branches, GEPs, etc.) cannot establish inter-thread
  // happens-before and are safe to cross.
  return true;
}

bool DominanceBasedElimination::willBeChecked(const Instruction *Inst) {
  // Same conditions as instrumentLoadOrStore: a swifterror slot or an
  // unsupported size gets no instrumentation at all.
  if (getLoadStorePointerOperand(Inst)->isSwiftError())
    return false;
  return getAccessSizeIndex(getLoadStoreType(Inst), Inst->getDataLayout()) >= 0;
}

bool DominanceBasedElimination::canCover(const Instruction *Inst) {
  if (!willBeChecked(Inst))
    return false;
  // A vtable pointer load becomes __tsan_vptr_read, an ordinary read check,
  // and can cover. A vtable pointer store becomes __tsan_vptr_update, which
  // returns without touching shadow when the stored value is unchanged.
  if (isa<StoreInst>(Inst) && isVtableAccess(Inst))
    return false;
  return isWithinOneCell(Inst);
}

bool DominanceBasedElimination::isWithinOneCell(const Instruction *Inst) {
  const uint64_t Size =
      Inst->getDataLayout().getTypeStoreSize(getLoadStoreType(Inst));
  return Size <= 8 && getLoadStoreAlignment(Inst).value() >= Size;
}

/// The object that groups the candidates for an access to Ptr: the one
/// underlying object found by looking through at most a few selects and phis,
/// or else getUnderlyingObject(Ptr). The search is bounded so that its cost per
/// access is constant.
static const Value *getCandidateKey(const Value *Ptr) {
  constexpr unsigned MaxValues = 8;
  const Value *Base = getUnderlyingObject(Ptr);
  const Value *Object = nullptr;
  SmallVector<const Value *, MaxValues> Worklist = {Base};
  SmallPtrSet<const Value *, MaxValues> Visited;
  while (!Worklist.empty()) {
    const Value *V = getUnderlyingObject(Worklist.pop_back_val());
    if (!Visited.insert(V).second)
      continue;
    if (Visited.size() > MaxValues)
      return Base;
    if (const auto *Sel = dyn_cast<SelectInst>(V)) {
      Worklist.push_back(Sel->getTrueValue());
      Worklist.push_back(Sel->getFalseValue());
      continue;
    }
    if (const auto *Phi = dyn_cast<PHINode>(V)) {
      if (Phi->getNumIncomingValues() > MaxValues)
        return Base;
      append_range(Worklist, Phi->incoming_values());
      continue;
    }
    if (Object && Object != V)
      return Base;
    Object = V;
  }
  return Object ? Object : Base;
}

void DominanceBasedElimination::computeAddress(const Value *Ptr,
                                               const DataLayout &DL,
                                               AccessInfo &AI) {
  // The address is Root + sum of Scale * Index + Offset, from the chain of
  // GEPs that leads to Ptr. Two accesses whose Root and scaled indices are
  // the same Values compute the same address up to the constant offset: each
  // Value's definition dominates both accesses, so it has the same value at
  // the dominating access A and at B.
  unsigned AS = Ptr->getType()->getPointerAddressSpace();
  unsigned BW = DL.getIndexSizeInBits(AS);
  if (BW > 64)
    return;
  // A chain longer than this gets no key and is left to AA. The bound also
  // ends a GEP cycle, which only unreachable code can hold.
  constexpr unsigned MaxChain = 8;
  APInt Offset(BW, 0);
  SmallMapVector<Value *, APInt, 4> Indices;
  const Value *Root = Ptr;
  for (unsigned Depth = 0; const auto *GEP = dyn_cast<GEPOperator>(Root);
       ++Depth) {
    if (Depth == MaxChain || !GEP->collectOffset(DL, BW, Indices, Offset))
      return;
    Root = GEP->getPointerOperand();
  }
  SmallVector<std::pair<const Value *, uint64_t>, 4> Terms;
  for (const auto &[V, Scale] : Indices)
    if (!Scale.isZero())
      Terms.emplace_back(V, Scale.getZExtValue());
  sort(Terms);
  SmallVector<uint64_t, 8> Key = {AS, reinterpret_cast<uintptr_t>(Root)};
  for (const auto &[V, Scale] : Terms) {
    Key.push_back(reinterpret_cast<uintptr_t>(V));
    Key.push_back(Scale);
  }
  auto It = AddrIds.find(Key);
  if (It == AddrIds.end()) {
    uint64_t *Copy = KeyAlloc.Allocate<uint64_t>(Key.size());
    llvm::copy(Key, Copy);
    It = AddrIds.try_emplace(ArrayRef(Copy, Key.size()), AddrIds.size() + 1)
             .first;
  }
  AI.AddrId = It->second;
  AI.AddrOffset = Offset;
}

void DominanceBasedElimination::computeFunctionInfo(Function &F) {
  const DataLayout &DL = F.getDataLayout();
  DenseMap<const Instruction *, size_t> Index;
  Index.reserve(AllInstr.size());
  for (size_t i = 0; i < AllInstr.size(); ++i)
    Index[AllInstr[i].Inst] = i;
  Accesses.resize(AllInstr.size());
  // One pass over the function; its cost is linear and not counted in steps.
  for (const BasicBlock &BB : F) {
    unsigned &BBUnsafe = NumUnsafe[&BB];
    unsigned Pos = 0;
    // An access in unreachable code is neither covered nor a coverer, and its
    // address may be a cycle of GEPs.
    const bool Reachable = DT.isReachableFromEntry(&BB);
    for (const Instruction &I : BB) {
      auto It = Index.find(&I);
      if (Reachable && It != Index.end()) {
        AccessInfo &AI = Accesses[It->second];
        AI.Key = getCandidateKey(getLoadStorePointerOperand(&I));
        computeAddress(getLoadStorePointerOperand(&I), DL, AI);
        AI.Pos = Pos;
        AI.UnsafeBefore = BBUnsafe;
        if (canCover(&I)) {
          Coverers[&BB][AI.Key].push_back(It->second);
          ++NumCoverers[AI.Key];
        }
      }
      if (!isInstrSafe(&I))
        ++BBUnsafe;
      ++Pos;
    }
  }
}

bool DominanceBasedElimination::spend() {
  if (FunctionSteps == 0) {
    FunctionLimitHit = true;
    return false;
  }
  if (AccessSteps == 0) {
    AccessLimitHit = true;
    return false;
  }
  --FunctionSteps;
  --AccessSteps;
  return true;
}

bool DominanceBasedElimination::computeCanReachEnd(
    const BasicBlock *BB, SmallPtrSetImpl<const BasicBlock *> &CanReachEnd) {
  SmallVector<const BasicBlock *, 16> Worklist;
  CanReachEnd.insert(BB);
  Worklist.push_back(BB);
  while (!Worklist.empty()) {
    if (!spend())
      return false;
    const BasicBlock *Cur = Worklist.pop_back_val();
    for (const BasicBlock *Pred : predecessors(Cur)) {
      if (!spend())
        return false;
      if (CanReachEnd.insert(Pred).second)
        Worklist.push_back(Pred);
    }
  }
  return true;
}

bool DominanceBasedElimination::isPathClear(size_t DomIdx, size_t CurrIdx) {
  // The accesses themselves are plain loads and stores, which never
  // synchronize, so the counts below need no adjustment for them.
  const BasicBlock *DomBB = AllInstr[DomIdx].Inst->getParent();
  const BasicBlock *CurrBB = AllInstr[CurrIdx].Inst->getParent();
  const AccessInfo &Dom = Accesses[DomIdx];
  const AccessInfo &Curr = Accesses[CurrIdx];
  const unsigned CurrBBUnsafe = NumUnsafe.lookup(CurrBB);

  // Intra-BB: only the instructions strictly between DomInst and CurrInst
  // can introduce synchronization. A loop around CurrBB is irrelevant here:
  // DomInst and CurrInst share a block with DomInst first, so every dynamic
  // execution of CurrInst is immediately preceded by DomInst within the same
  // iteration.
  if (DomBB == CurrBB)
    return Curr.UnsafeBefore == Dom.UnsafeBefore;

  // Inter-BB: every path from DomInst to CurrInst is covered by four regions.
  //
  // Region 1 - suffix of DomBB (instructions after DomInst in DomInst's block).
  // These execute on every path from DomInst before leaving the block.
  if (NumUnsafe.lookup(DomBB) != Dom.UnsafeBefore)
    return false;

  // Region 2 - prefix of CurrBB (instructions before CurrInst in CurrInst's
  // block). These execute on every path that arrives at CurrInst.
  // findCoveringAccess tries no candidate in another block in that case; the
  // check keeps this function correct on its own.
  if (Curr.UnsafeBefore)
    return false;

  // The reverse-reachability set of CurrBB, for the searches below. It is
  // computed only after the two checks above, which cost no step.
  SmallPtrSet<const BasicBlock *, 32> CanReachEnd;
  if (!computeCanReachEnd(CurrBB, CanReachEnd))
    return false;

  // Forward search that visits every block reachable from the given seed
  // successors while staying inside the cone (CanReachEnd) and never passing
  // back through CurrBB. Returns false if any visited block synchronizes.
  // Restricting traversal to CanReachEnd (the reverse-reachability set of
  // CurrBB) ensures we only inspect blocks that lie on a path to CurrBB;
  // blocks on diverging paths that never reach CurrBB must not veto the
  // elimination.
  auto ConeBlocksClear = [&](auto Seeds) {
    SmallPtrSet<const BasicBlock *, 32> Visited;
    SmallVector<const BasicBlock *, 16> Worklist;
    auto Enqueue = [&](const BasicBlock *BB) {
      if (CanReachEnd.count(BB) && BB != CurrBB && Visited.insert(BB).second)
        Worklist.push_back(BB);
    };
    for (const BasicBlock *Succ : Seeds) {
      if (!spend())
        return false;
      Enqueue(Succ);
    }
    while (!Worklist.empty()) {
      if (!spend())
        return false;
      const BasicBlock *BB = Worklist.pop_back_val();
      if (NumUnsafe.lookup(BB))
        return false;
      for (const BasicBlock *Succ : successors(BB)) {
        if (!spend())
          return false;
        Enqueue(Succ);
      }
    }
    return true;
  };

  // Region 3 - intermediate blocks on a loop-free path from DomBB to CurrBB.
  if (!ConeBlocksClear(successors(DomBB)))
    return false;

  // Region 4 - loop back-edge. If CurrInst can be reached again from itself,
  // then between two consecutive dynamic executions of CurrInst the program
  // runs CurrInst -> (suffix of CurrBB) -> ... -> (prefix of CurrBB) ->
  // CurrInst. DomInst dominates CurrInst but, lying outside the loop, may
  // execute only once and therefore cannot cover the later executions of
  // CurrInst unless this back-edge path is itself synchronization-free. (When
  // DomInst is inside the loop it re-executes every iteration and covers
  // CurrInst directly; this check may then reject soundly-eliminable cases,
  // but it is never unsound.) The cycle exists iff some successor of CurrBB can
  // still reach CurrBB, i.e. is in CanReachEnd.
  bool CurrInCycle = false;
  for (const BasicBlock *Succ : successors(CurrBB)) {
    if (!spend())
      return false;
    if (CanReachEnd.count(Succ)) {
      CurrInCycle = true;
      break;
    }
  }
  if (CurrInCycle) {
    // Suffix of CurrBB (instructions after CurrInst), which executes before the
    // back-edge re-enters CurrBB. CurrBB's prefix is already covered by
    // Region 2, so the two checks together cover the whole block.
    if (CurrBBUnsafe != Curr.UnsafeBefore)
      return false;
    // Blocks on the CurrBB -> CurrBB back-edge path.
    if (!ConeBlocksClear(successors(CurrBB)))
      return false;
  }

  return true;
}

/// Whether the first GEPs of the chain that computes Ptr use undef or poison.
/// Two uses of undef may differ, but the address keys and AA's decomposition
/// of the first MaxLookupSearchDepth GEPs treat them as the same value. Past
/// those, two addresses agree only through a common Value, which has one value.
static bool addressMayUseUndef(const Value *Ptr) {
  for (unsigned Depth = 0; Depth <= MaxLookupSearchDepth; ++Depth) {
    Ptr = Ptr->stripPointerCasts();
    if (isa<UndefValue>(Ptr))
      return true;
    const auto *GEP = dyn_cast<GEPOperator>(Ptr);
    if (!GEP)
      return false;
    if (any_of(GEP->indices(), [](const Use &U) { return isa<UndefValue>(U); }))
      return true;
    Ptr = GEP->getPointerOperand();
  }
  return false;
}

bool DominanceBasedElimination::findCoveringAccess(
    size_t i, const SmallVectorImpl<bool> &ToRemove) {
  const InstructionInfo &CurrII = AllInstr[i];
  Instruction *CurrInst = CurrII.Inst;
  LLVM_DEBUG(dbgs() << "\nAnalyzing: " << *CurrInst << "\n");
  const BasicBlock *CurrBB = CurrInst->getParent();
  const AccessInfo &Curr = Accesses[i];

  const DomTreeNode *CurrDTNode = DT.getNode(CurrBB);
  if (!CurrDTNode)
    return false;

  if (addressMayUseUndef(getLoadStorePointerOperand(CurrInst)))
    return false;
  const MemoryLocation CurrLoc = MemoryLocation::get(CurrInst);
  // A vtable pointer load is covered only by another one, so that a race on
  // it is still reported as a race on the vptr.
  const bool CurrIsVptr = isVtableAccess(CurrInst);

  // A dominating access A must be in a block that is an ancestor of CurrBB in
  // the dominator tree (condition 1). Walking up from CurrBB's node to the
  // tree root visits exactly those blocks, and in each only the accesses with
  // CurrInst's candidate key that can cover are tried. Unseen counts the
  // accesses with that key in blocks not yet visited; once it is zero, no
  // block higher up holds a candidate. A candidate in another block has no
  // clear path if an instruction before CurrInst in CurrBB may synchronize
  // (Region 2 in isPathClear), so then the walk does not leave CurrBB.
  unsigned Unseen = NumCoverers.lookup(Curr.Key);
  unsigned AliasQueries = 0;
  for (const DomTreeNode *IDomNode = CurrDTNode; IDomNode;
       IDomNode = IDomNode->getIDom()) {
    const BasicBlock *DomBB = IDomNode->getBlock();
    if (DomBB != CurrBB && (Unseen == 0 || Curr.UnsafeBefore || !spend()))
      return false;

    auto BIt = Coverers.find(DomBB);
    if (BIt == Coverers.end())
      continue;
    auto CIt = BIt->second.find(Curr.Key);
    if (CIt == BIt->second.end())
      continue;
    Unseen -= CIt->second.size();

    // Try the candidates nearest to CurrInst first: covering is transitive,
    // so the nearest coverer is enough, and the search stops at the first
    // candidate whose path is not clear (see below). When DomBB == CurrBB,
    // only the accesses before CurrInst in program order dominate it; the
    // list is in program order, so they are a prefix of it.
    ArrayRef<size_t> Cands = CIt->second;
    if (DomBB == CurrBB) {
      const size_t *End = partition_point(
          Cands, [&](size_t D) { return Accesses[D].Pos < Curr.Pos; });
      Cands = Cands.take_front(End - Cands.begin());
    }
    for (size_t DomIndex : reverse(Cands)) {
      if (!spend())
        return false;
      if (ToRemove[DomIndex])
        continue; // already eliminated

      const InstructionInfo &DomII = AllInstr[DomIndex];
      Instruction *DomInst = DomII.Inst;
      LLVM_DEBUG(dbgs() << "Candidate: " << *DomInst << "\n");
      if (CurrIsVptr != isVtableAccess(DomInst))
        continue;

      // Condition (2): same memory location.
      // MustAlias means the locations start at the same address; it does NOT
      // compare access sizes - two MemoryLocations with the same pointer but
      // different sizes both return MustAlias. We therefore check sizes
      // separately: DomInst must cover at least as many bytes as CurrInst,
      // otherwise races on the extra bytes in CurrInst's range would not be
      // detected by DomInst's instrumentation call.
      // The same address computation decides without an alias query: the same
      // location if and only if the constant offsets agree. Otherwise ask AA,
      // at most -tsan-omit-by-dominance-alias-query-limit times per access.
      const MemoryLocation DomLoc = MemoryLocation::get(DomInst);
      const AccessInfo &Dom = Accesses[DomIndex];
      if (Curr.AddrId && Curr.AddrId == Dom.AddrId) {
        if (Curr.AddrOffset != Dom.AddrOffset)
          continue;
      } else {
        if (AliasQueries == Opts.tsan_omit_by_dominance_alias_query_limit)
          continue;
        ++AliasQueries;
        if (!BAA.isMustAlias(CurrLoc, DomLoc))
          continue;
      }
      // Require both sizes to be known, non-scalable, and DomSize >= CurrSize.
      if (!DomLoc.Size.hasValue() || !CurrLoc.Size.hasValue() ||
          DomLoc.Size.isScalable() || CurrLoc.Size.isScalable() ||
          DomLoc.Size.getValue().getFixedValue() <
              CurrLoc.Size.getValue().getFixedValue())
        continue;

      // Condition (4): synchronization-free path (checked last because it
      // involves CFG traversal and is the most expensive test). It is checked
      // for at most one candidate per access, so nothing is cached.
      if (isPathClear(DomIndex, i)) {
        LLVM_DEBUG(dbgs() << "TSAN: Omitting " << *CurrInst << " (dominated by "
                          << *DomInst << ")\n");
        return true;
      }
      // Either a step limit was reached, or isPathClear found an instruction
      // that may synchronize. It would find one for every farther candidate F
      // as well: F dominates DomInst, the checks of CurrBB's prefix and of the
      // back-edge paths do not depend on the candidate, and every instruction
      // checked after DomInst lies after F in F's block, in a block of F's
      // cone, or in CurrBB's prefix. (DomInst's block is in F's cone: a path
      // from F to it need not pass CurrBB, since that block dominates CurrBB.)
      return false;
    }
  }
  return false;
}

void DominanceBasedElimination::run() {
  LLVM_DEBUG(dbgs() << "Starting dominance-based elimination\n");
  if (AllInstr.empty())
    return;

  computeFunctionInfo(*AllInstr.front().Inst->getFunction());
  SmallVector<bool, 16> ToRemove(AllInstr.size(), false);
  unsigned RemovedCount = 0;

  for (size_t i = 0; i < AllInstr.size(); ++i) {
    // Condition (3): only reads are omitted. An access that gets no
    // instrumentation has nothing to save, and one that may span two cells is
    // not covered by any coverer.
    if (isa<StoreInst>(AllInstr[i].Inst) || !willBeChecked(AllInstr[i].Inst) ||
        !isWithinOneCell(AllInstr[i].Inst))
      continue;
    AccessSteps = Opts.tsan_omit_by_dominance_access_step_limit;
    AccessLimitHit = false;
    if (findCoveringAccess(i, ToRemove)) {
      ToRemove[i] = true;
      RemovedCount++;
    }
    if (AccessLimitHit)
      NumDominanceAccessLimit++;
    if (FunctionLimitHit) {
      // Keep the instrumentation of every access not yet decided.
      NumDominanceFunctionLimit++;
      break;
    }
  }
  MaxDominanceFunctionSteps.updateMax(
      Opts.tsan_omit_by_dominance_function_step_limit - FunctionSteps);

  LLVM_DEBUG(dbgs() << "\nFinal instruction status:\n";
             for (size_t i = 0; i < AllInstr.size(); ++i) dbgs()
             << "[" << (ToRemove[i] ? "REMOVED" : "KEPT") << "]\t"
             << *AllInstr[i].Inst << "\n");

  if (RemovedCount > 0) {
    auto It = ToRemove.begin();
    erase_if(AllInstr, [&](const InstructionInfo &) { return *It++; });
    NumOmittedReadsByDominance += RemovedCount;
  }
  LLVM_DEBUG(dbgs() << "Dominance elimination complete\n");
}

void ThreadSanitizer::InsertRuntimeIgnores(Function &F) {
  InstrumentationIRBuilder IRB(F.getEntryBlock().getFirstNonPHIIt());
  IRB.CreateCall(TsanIgnoreBegin);
  EscapeEnumerator EE(F, "tsan_ignore_cleanup",
                      Opts.tsan_handle_cxx_exceptions);
  while (IRBuilder<> *AtExit = EE.Next()) {
    InstrumentationIRBuilder::ensureDebugInfo(*AtExit, F);
    AtExit->CreateCall(TsanIgnoreEnd);
  }
}

bool ThreadSanitizer::sanitizeFunction(Function &F,
                                       const TargetLibraryInfo &TLI) {
  // This is required to prevent instrumenting call to __tsan_init from within
  // the module constructor.
  if (F.getName() == kTsanModuleCtorName)
    return false;
  // Naked functions can not have prologue/epilogue
  // (__tsan_func_entry/__tsan_func_exit) generated, so don't instrument them at
  // all.
  if (F.hasFnAttribute(Attribute::Naked))
    return false;

  // __attribute__(disable_sanitizer_instrumentation) prevents all kinds of
  // instrumentation.
  if (F.hasFnAttribute(Attribute::DisableSanitizerInstrumentation))
    return false;

  initialize(*F.getParent(), TLI);
  SmallVector<InstructionInfo, 8> AllLoadsAndStores;
  SmallVector<Instruction*, 8> LocalLoadsAndStores;
  SmallVector<Instruction*, 8> AtomicAccesses;
  SmallVector<Instruction*, 8> MemIntrinCalls;
  bool Res = false;
  bool HasCalls = false;
  bool SanitizeFunction = F.hasFnAttribute(Attribute::SanitizeThread);
  const DataLayout &DL = F.getDataLayout();

  // Traverse all instructions, collect loads/stores/returns, check for calls.
  for (auto &BB : F) {
    for (auto &Inst : BB) {
      // Skip instructions inserted by another instrumentation.
      if (Inst.hasMetadata(LLVMContext::MD_nosanitize))
        continue;
      if (isTsanAtomic(&Inst))
        AtomicAccesses.push_back(&Inst);
      else if (isa<LoadInst>(Inst) || isa<StoreInst>(Inst))
        LocalLoadsAndStores.push_back(&Inst);
      else if (isa<CallInst>(Inst) || isa<InvokeInst>(Inst)) {
        if (CallInst *CI = dyn_cast<CallInst>(&Inst))
          maybeMarkSanitizerLibraryCallNoBuiltin(CI, &TLI);
        if (isa<MemIntrinsic>(Inst))
          MemIntrinCalls.push_back(&Inst);
        HasCalls = true;
        chooseInstructionsToInstrument(LocalLoadsAndStores, AllLoadsAndStores,
                                       DL);
      }
    }
    chooseInstructionsToInstrument(LocalLoadsAndStores, AllLoadsAndStores, DL);
  }

  // Only a read can be covered, and only by another access, so the analyses
  // are not computed for a function with fewer than two accesses or no read.
  if (FAM && AllLoadsAndStores.size() > 1 &&
      any_of(AllLoadsAndStores, [](const InstructionInfo &II) {
        return !isa<StoreInst>(II.Inst);
      })) {
    DominanceBasedElimination DBE(Opts, AllLoadsAndStores,
                                  FAM->getResult<DominatorTreeAnalysis>(F),
                                  FAM->getResult<AAManager>(F));
    DBE.run();
  }

  // We have collected all loads and stores.
  // FIXME: many of these accesses do not need to be checked for races
  // (e.g. variables that do not escape, etc).

  // Instrument memory accesses only if we want to report bugs in the function.
  if (Opts.tsan_instrument_memory_accesses && SanitizeFunction)
    for (const auto &II : AllLoadsAndStores) {
      Res |= instrumentLoadOrStore(II, DL);
    }

  // Instrument atomic memory accesses in any case (they can be used to
  // implement synchronization).
  if (Opts.tsan_instrument_atomics)
    for (auto *Inst : AtomicAccesses) {
      Res |= instrumentAtomic(Inst, DL);
    }

  if (Opts.tsan_instrument_memintrinsics && SanitizeFunction)
    for (auto *Inst : MemIntrinCalls) {
      Res |= instrumentMemIntrinsic(Inst);
    }

  if (F.hasFnAttribute("sanitize_thread_no_checking_at_run_time")) {
    assert(!F.hasFnAttribute(Attribute::SanitizeThread));
    if (HasCalls)
      InsertRuntimeIgnores(F);
  }

  // Instrument function entry/exit points if there were instrumented accesses.
  if ((Res || HasCalls) && Opts.tsan_instrument_func_entry_exit) {
    InstrumentationIRBuilder IRB(F.getEntryBlock().getFirstNonPHIIt());
    auto ProgramAsPtrTy = PointerType::get(F.getParent()->getContext(),
                                           DL.getProgramAddressSpace());
    Value *ReturnAddress = IRB.CreateIntrinsic(
        Intrinsic::returnaddress, {ProgramAsPtrTy}, IRB.getInt32(0));
    IRB.CreateCall(TsanFuncEntry, ReturnAddress);

    EscapeEnumerator EE(F, "tsan_cleanup", Opts.tsan_handle_cxx_exceptions);
    while (IRBuilder<> *AtExit = EE.Next()) {
      InstrumentationIRBuilder::ensureDebugInfo(*AtExit, F);
      AtExit->CreateCall(TsanFuncExit, {});
    }
    Res = true;
  }
  return Res;
}

bool ThreadSanitizer::instrumentLoadOrStore(const InstructionInfo &II,
                                            const DataLayout &DL) {
  InstrumentationIRBuilder IRB(II.Inst);
  const bool IsWrite = isa<StoreInst>(*II.Inst);
  Value *Addr = IsWrite ? cast<StoreInst>(II.Inst)->getPointerOperand()
                        : cast<LoadInst>(II.Inst)->getPointerOperand();
  Type *OrigTy = getLoadStoreType(II.Inst);

  // swifterror memory addresses are mem2reg promoted by instruction selection.
  // As such they cannot have regular uses like an instrumentation function and
  // it makes no sense to track them as memory.
  if (Addr->isSwiftError())
    return false;

  int Idx = getMemoryAccessFuncIndex(OrigTy, Addr, DL);
  if (Idx < 0)
    return false;
  if (IsWrite && isVtableAccess(II.Inst)) {
    LLVM_DEBUG(dbgs() << "  VPTR : " << *II.Inst << "\n");
    Value *StoredValue = cast<StoreInst>(II.Inst)->getValueOperand();
    // StoredValue may be a vector type if we are storing several vptrs at once.
    // In this case, just take the first element of the vector since this is
    // enough to find vptr races.
    if (isa<VectorType>(StoredValue->getType()))
      StoredValue = IRB.CreateExtractElement(
          StoredValue, ConstantInt::get(IRB.getInt32Ty(), 0));
    if (StoredValue->getType()->isIntegerTy())
      StoredValue = IRB.CreateIntToPtr(StoredValue, IRB.getPtrTy());
    // Call TsanVptrUpdate.
    IRB.CreateCall(TsanVptrUpdate, {Addr, StoredValue});
    NumInstrumentedVtableWrites++;
    return true;
  }
  if (!IsWrite && isVtableAccess(II.Inst)) {
    IRB.CreateCall(TsanVptrLoad, Addr);
    NumInstrumentedVtableReads++;
    return true;
  }

  const Align Alignment = IsWrite ? cast<StoreInst>(II.Inst)->getAlign()
                                  : cast<LoadInst>(II.Inst)->getAlign();
  const bool IsCompoundRW = Opts.tsan_compound_read_before_write &&
                            (II.Flags & InstructionInfo::kCompoundRW);
  const bool IsVolatile = Opts.tsan_distinguish_volatile &&
                          (IsWrite ? cast<StoreInst>(II.Inst)->isVolatile()
                                   : cast<LoadInst>(II.Inst)->isVolatile());
  assert((!IsVolatile || !IsCompoundRW) && "Compound volatile invalid!");

  const uint32_t TypeSize = DL.getTypeStoreSizeInBits(OrigTy);
  FunctionCallee OnAccessFunc = nullptr;
  if (Alignment >= Align(8) || (Alignment.value() % (TypeSize / 8)) == 0) {
    if (IsCompoundRW)
      OnAccessFunc = TsanCompoundRW[Idx];
    else if (IsVolatile)
      OnAccessFunc = IsWrite ? TsanVolatileWrite[Idx] : TsanVolatileRead[Idx];
    else
      OnAccessFunc = IsWrite ? TsanWrite[Idx] : TsanRead[Idx];
  } else {
    if (IsCompoundRW)
      OnAccessFunc = TsanUnalignedCompoundRW[Idx];
    else if (IsVolatile)
      OnAccessFunc = IsWrite ? TsanUnalignedVolatileWrite[Idx]
                             : TsanUnalignedVolatileRead[Idx];
    else
      OnAccessFunc = IsWrite ? TsanUnalignedWrite[Idx] : TsanUnalignedRead[Idx];
  }
  IRB.CreateCall(OnAccessFunc, Addr);
  if (IsCompoundRW || IsWrite)
    NumInstrumentedWrites++;
  if (IsCompoundRW || !IsWrite)
    NumInstrumentedReads++;
  return true;
}

static ConstantInt *createOrdering(IRBuilder<> *IRB, AtomicOrdering ord) {
  uint32_t v = 0;
  switch (ord) {
    case AtomicOrdering::NotAtomic:
      llvm_unreachable("unexpected atomic ordering!");
    case AtomicOrdering::Unordered:              [[fallthrough]];
    case AtomicOrdering::Monotonic:              v = 0; break;
    // Not specified yet:
    // case AtomicOrdering::Consume:                v = 1; break;
    case AtomicOrdering::Acquire:                v = 2; break;
    case AtomicOrdering::Release:                v = 3; break;
    case AtomicOrdering::AcquireRelease:         v = 4; break;
    case AtomicOrdering::SequentiallyConsistent: v = 5; break;
  }
  return IRB->getInt32(v);
}

// If a memset intrinsic gets inlined by the code gen, we will miss races on it.
// So, we either need to ensure the intrinsic is not inlined, or instrument it.
// We do not instrument memset/memmove/memcpy intrinsics (too complicated),
// instead we simply replace them with regular function calls, which are then
// intercepted by the run-time.
// Since tsan is running after everyone else, the calls should not be
// replaced back with intrinsics. If that becomes wrong at some point,
// we will need to call e.g. __tsan_memset to avoid the intrinsics.
bool ThreadSanitizer::instrumentMemIntrinsic(Instruction *I) {
  InstrumentationIRBuilder IRB(I);
  if (MemSetInst *M = dyn_cast<MemSetInst>(I)) {
    Value *Cast1 = IRB.CreateIntCast(M->getArgOperand(1), IRB.getInt32Ty(), false);
    Value *Cast2 = IRB.CreateIntCast(M->getArgOperand(2), IntptrTy, false);
    IRB.CreateCall(
        MemsetFn,
        {M->getArgOperand(0),
         Cast1,
         Cast2});
    I->eraseFromParent();
  } else if (MemTransferInst *M = dyn_cast<MemTransferInst>(I)) {
    IRB.CreateCall(
        isa<MemCpyInst>(M) ? MemcpyFn : MemmoveFn,
        {M->getArgOperand(0),
         M->getArgOperand(1),
         IRB.CreateIntCast(M->getArgOperand(2), IntptrTy, false)});
    I->eraseFromParent();
  }
  return false;
}

// Both llvm and ThreadSanitizer atomic operations are based on C++11/C1x
// standards.  For background see C++11 standard.  A slightly older, publicly
// available draft of the standard (not entirely up-to-date, but close enough
// for casual browsing) is available here:
// http://www.open-std.org/jtc1/sc22/wg21/docs/papers/2011/n3242.pdf
// The following page contains more background information:
// http://www.hpl.hp.com/personal/Hans_Boehm/c++mm/

bool ThreadSanitizer::instrumentAtomic(Instruction *I, const DataLayout &DL) {
  InstrumentationIRBuilder IRB(I);
  if (LoadInst *LI = dyn_cast<LoadInst>(I)) {
    Value *Addr = LI->getPointerOperand();
    Type *OrigTy = LI->getType();
    int Idx = getMemoryAccessFuncIndex(OrigTy, Addr, DL);
    if (Idx < 0)
      return false;
    Value *Args[] = {Addr,
                     createOrdering(&IRB, LI->getOrdering())};
    Value *C = IRB.CreateCall(TsanAtomicLoad[Idx], Args);
    Value *Cast = IRB.CreateBitOrPointerCast(C, OrigTy);
    I->replaceAllUsesWith(Cast);
    I->eraseFromParent();
  } else if (StoreInst *SI = dyn_cast<StoreInst>(I)) {
    Value *Addr = SI->getPointerOperand();
    int Idx =
        getMemoryAccessFuncIndex(SI->getValueOperand()->getType(), Addr, DL);
    if (Idx < 0)
      return false;
    const unsigned ByteSize = 1U << Idx;
    const unsigned BitSize = ByteSize * 8;
    Type *Ty = Type::getIntNTy(IRB.getContext(), BitSize);
    Value *Args[] = {Addr,
                     IRB.CreateBitOrPointerCast(SI->getValueOperand(), Ty),
                     createOrdering(&IRB, SI->getOrdering())};
    IRB.CreateCall(TsanAtomicStore[Idx], Args);
    SI->eraseFromParent();
  } else if (AtomicRMWInst *RMWI = dyn_cast<AtomicRMWInst>(I)) {
    Value *Addr = RMWI->getPointerOperand();
    int Idx =
        getMemoryAccessFuncIndex(RMWI->getValOperand()->getType(), Addr, DL);
    if (Idx < 0)
      return false;
    FunctionCallee F = TsanAtomicRMW[RMWI->getOperation()][Idx];
    if (!F)
      return false;
    const unsigned ByteSize = 1U << Idx;
    const unsigned BitSize = ByteSize * 8;
    Type *Ty = Type::getIntNTy(IRB.getContext(), BitSize);
    Value *Val = RMWI->getValOperand();
    Value *Args[] = {Addr, IRB.CreateBitOrPointerCast(Val, Ty),
                     createOrdering(&IRB, RMWI->getOrdering())};
    Value *C = IRB.CreateCall(F, Args);
    I->replaceAllUsesWith(IRB.CreateBitOrPointerCast(C, Val->getType()));
    I->eraseFromParent();
  } else if (AtomicCmpXchgInst *CASI = dyn_cast<AtomicCmpXchgInst>(I)) {
    Value *Addr = CASI->getPointerOperand();
    Type *OrigOldValTy = CASI->getNewValOperand()->getType();
    int Idx = getMemoryAccessFuncIndex(OrigOldValTy, Addr, DL);
    if (Idx < 0)
      return false;
    const unsigned ByteSize = 1U << Idx;
    const unsigned BitSize = ByteSize * 8;
    Type *Ty = Type::getIntNTy(IRB.getContext(), BitSize);
    Value *CmpOperand =
      IRB.CreateBitOrPointerCast(CASI->getCompareOperand(), Ty);
    Value *NewOperand =
      IRB.CreateBitOrPointerCast(CASI->getNewValOperand(), Ty);
    Value *Args[] = {Addr,
                     CmpOperand,
                     NewOperand,
                     createOrdering(&IRB, CASI->getSuccessOrdering()),
                     createOrdering(&IRB, CASI->getFailureOrdering())};
    CallInst *C = IRB.CreateCall(TsanAtomicCAS[Idx], Args);
    Value *Success = IRB.CreateICmpEQ(C, CmpOperand);
    Value *OldVal = C;
    if (Ty != OrigOldValTy) {
      // The value is a pointer, so we need to cast the return value.
      OldVal = IRB.CreateIntToPtr(C, OrigOldValTy);
    }

    Value *Res =
      IRB.CreateInsertValue(PoisonValue::get(CASI->getType()), OldVal, 0);
    Res = IRB.CreateInsertValue(Res, Success, 1);

    I->replaceAllUsesWith(Res);
    I->eraseFromParent();
  } else if (FenceInst *FI = dyn_cast<FenceInst>(I)) {
    Value *Args[] = {createOrdering(&IRB, FI->getOrdering())};
    FunctionCallee F = FI->getSyncScopeID() == SyncScope::SingleThread
                           ? TsanAtomicSignalFence
                           : TsanAtomicThreadFence;
    IRB.CreateCall(F, Args);
    FI->eraseFromParent();
  }
  return true;
}

int ThreadSanitizer::getMemoryAccessFuncIndex(Type *OrigTy, Value *Addr,
                                              const DataLayout &DL) {
  int Idx = getAccessSizeIndex(OrigTy, DL);
  if (Idx < 0) {
    // Ignore all unusual sizes.
    if (!OrigTy->isScalableTy())
      NumAccessesWithBadSize++;
    return -1;
  }
  assert(static_cast<size_t>(Idx) < kNumberOfAccessSizes);
  return Idx;
}
