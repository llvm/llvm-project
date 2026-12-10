//===- bolt/Passes/DeduBB.cpp - Fold repeated machine code ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// DeduBB folds machine code that repeats across a binary. This part folds
// tail-call endings. Many blocks end with the same instructions and then leave
// the function with a return or a tail call, direct or indirect (`jmp *%rax`,
// `br x16`):
//
//   x86-64:
//   foo:                          bar:
//     ...                           ...
//     mov  %rbx, %rdi               mov  %rbx, %rdi
//     pop  %rbx                     pop  %rbx
//     jmp  free                     jmp  free
//
//   AArch64:
//   foo:                          bar:
//     ...                           ...
//     mov  x0, x19                  mov  x0, x19
//     ldp  x29, x30, [sp], #16      ldp  x29, x30, [sp], #16
//     b    free                     b    free
//
// One copy stays, the master, and the other copies jump to it:
//
//   x86-64:
//   foo:                          bar:
//     ...                           ...
//     jmp  bar.end                bar.end:
//                                   mov  %rbx, %rdi
//                                   pop  %rbx
//                                   jmp  free
//
//   AArch64:
//   foo:                          bar:
//     ...                           ...
//     b    bar.end                bar.end:
//                                   mov  x0, x19
//                                   ldp  x29, x30, [sp], #16
//                                   b    free
//
// The jump changes no register or stack slot, and the ending leaves the
// function, so nothing comes back to foo. An unwinder stopped in the master
// uses bar's unwind rules, so an ending is shared only if foo and bar have the
// same rules at each of its instructions.
//
// Steps:
//   1. Collect the blocks that end in a return or a tail call (direct or
//      indirect).
//   2. Give each instruction a key. Same key, same instruction. An
//      instruction that must stay gets no key, and an ending stops there.
//   3. Put each block's instructions, from the end, into a trie. Blocks that
//      reach the same node share that ending.
//   4. Pick a master for each shared ending.
//   5. Replace the ending in the other blocks with a jump to the master, if
//      the jump is smaller.
//
//===----------------------------------------------------------------------===//

#include "bolt/Passes/DeduBB.h"
#include "bolt/Core/BinaryFunction.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/MC/MCCodeEmitter.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/Support/CommandLine.h"
#include <map>

#define DEBUG_TYPE "bolt-dedubb"

using namespace llvm;
using namespace bolt;

namespace opts {
extern cl::OptionCategory BoltOptCategory;

cl::opt<bool> DeduBBFlag("dedubb",
                         cl::desc("fold repeated machine code into one copy"),
                         cl::cat(BoltOptCategory));

static cl::opt<bool>
    DeduBBColdOnly("dedubb-cold-only",
                   cl::desc("with --dedubb, fold only code that never ran in "
                            "the profile"),
                   cl::cat(BoltOptCategory));
} // namespace opts

namespace {

/// One instruction of a block that ends in a return or a tail call.
struct BlockInst {
  uint32_t Pos = 0;  ///< Index of its first MCInst in the block.
  uint32_t Size = 0; ///< Size in bytes, with its prefix.
  uint32_t Key = 0;  ///< Equal keys: equal instructions. 0: it stays here.
};

/// A block that ends in a return or a tail call.
struct Candidate {
  BinaryFunction *BF = nullptr;
  BinaryBasicBlock *BB = nullptr;
  std::vector<BlockInst> Insts;
};

/// A block whose ending is replaced by a jump to the same ending in another
/// block, the master.
struct Fold {
  uint32_t Block;  ///< Index into the candidates.
  uint32_t Master; ///< Index into the candidates.
  uint32_t Length; ///< Number of instructions in the shared ending.
  uint32_t Bytes;  ///< Size of the shared ending.
};

//===----------------------------------------------------------------------===//
// Step 2: the key of an instruction.
//===----------------------------------------------------------------------===//

/// The encoded bytes of `Inst`, or "" if they are not known yet (an operand
/// is still a symbol).
std::string encodeBytes(const BinaryContext &BC, const MCInst &Inst) {
  for (unsigned I = 0, N = MCPlus::getNumPrimeOperands(Inst); I < N; ++I) {
    const MCOperand &Op = Inst.getOperand(I);
    if (!Op.isReg() && !Op.isImm() && !Op.isSFPImm() && !Op.isDFPImm())
      return "";
  }
  // A fixup means the bytes depend on where the code ends up.
  SmallString<16> Code;
  SmallVector<MCFixup, 1> Fixups;
  BC.MCE->encodeInstruction(Inst, Code, Fixups, *BC.STI);
  if (!Fixups.empty())
    return "";
  return std::string(Code);
}

/// "b" and the encoded bytes of `Inst`, with their number in `Size`, or "".
std::string bytesKey(const BinaryContext &BC, const MCInst &Inst,
                     uint32_t &Size) {
  const std::string Bytes = encodeBytes(BC, Inst);
  Size = Bytes.size();
  return Bytes.empty() ? "" : "b" + Bytes;
}

/// Whether a tail call to a function named `Names` must stay where it is.
bool isSpecialCallee(ArrayRef<StringRef> Names) {
  // Functions that return twice.
  static const StringRef ReturnsTwice[] = {
      "setjmp",      "_setjmp",      "__setjmp", "sigsetjmp",
      "__sigsetjmp", "savectx",      "vfork",    "__vfork",
      "getcontext",  "__getcontext", "qsetjmp"};
  // Profiling hooks, which look at their return address.
  static const StringRef Hooks[] = {"__fentry__",
                                    "mcount",
                                    "_mcount",
                                    "__mcount",
                                    "__cyg_profile_func_enter",
                                    "__cyg_profile_func_exit"};
  // The thread-local storage resolver, which the linker may rewrite calls to.
  static const StringRef TLS[] = {"__tls_get_addr", "___tls_get_addr"};
  // Sanitizer hooks, and thunks that some tools find by the address of every
  // jump to them.
  static const StringRef Prefixes[] = {"__sanitizer_cov",
                                       "__asan_",
                                       "__tsan_",
                                       "__msan_",
                                       "__hwasan_",
                                       "__x86_return_thunk",
                                       "__x86_indirect_thunk",
                                       "__x86_indirect_call_thunk",
                                       "__x86_indirect_jump_thunk",
                                       "__llvm_retpoline_",
                                       "__llvm_lvi_thunk_"};
  for (StringRef Name : Names) {
    if (is_contained(ReturnsTwice, Name) || is_contained(Hooks, Name) ||
        is_contained(TLS, Name))
      return true;
    for (StringRef Prefix : Prefixes)
      if (Name.starts_with(Prefix))
        return true;
  }
  return false;
}

/// The key of a direct tail call: "t", then the function and the entry point
/// it jumps to. "" if the call must stay where it is.
std::string tailCallKey(const BinaryContext &BC, const MCInst &Inst) {
  // A plain symbol, with no offset added.
  if (MCPlus::getNumPrimeOperands(Inst) == 0 || !Inst.getOperand(0).isExpr())
    return "";
  const auto *Ref = dyn_cast<MCSymbolRefExpr>(Inst.getOperand(0).getExpr());
  if (!Ref || Ref->getSpecifier() != 0)
    return "";

  // The function it jumps to, and which of its entry points.
  uint64_t EntryID = 0;
  const BinaryFunction *Target =
      BC.getFunctionForSymbol(&Ref->getSymbol(), &EntryID);
  if (!Target)
    return "";
  // Its names, without the @PLT that BOLT adds to PLT entries.
  SmallVector<StringRef, 4> Names;
  for (StringRef Name : Target->getNames()) {
    Name.consume_back("@PLT");
    Names.push_back(Name);
  }
  if (isSpecialCallee(Names))
    return "";
  // Two jumps to the same function and entry point get the same key.
  return ("t" + Twine(Target->getFunctionNumber()) + "." + Twine(EntryID))
      .str();
}

/// Whether `Inst` changes the control flow.
bool isControlFlow(const BinaryContext &BC, const MCInst &Inst) {
  const MCInstrDesc &Desc = BC.MII->get(Inst.getOpcode());
  return Desc.isCall() || Desc.isBranch() || Desc.isIndirectBranch() ||
         Desc.isReturn() || Desc.isTerminator() ||
         Desc.mayAffectControlFlow(Inst, *BC.MRI) || BC.MIB->isCall(Inst) ||
         BC.MIB->isTailCall(Inst) || BC.MIB->isBranch(Inst) ||
         BC.MIB->isReturn(Inst);
}

/// x86-64: whether `Inst` behaves the same when it runs from the master's
/// address instead of its own.
bool canMoveX86(const BinaryContext &BC, const MCInst &Inst) {
  const MCInstrDesc &Desc = BC.MII->get(Inst.getOpcode());
  const StringRef Name = BC.MII->getName(Inst.getOpcode());
  // Calls and traps.
  if (Desc.isCall() || Desc.isTrap())
    return false;
  // System and CET instructions. LLVM marks even `ret` as having unmodeled
  // side effects, so that flag can't be used here.
  static const StringRef SystemPrefixes[] = {
      "SYSCALL",     "SYSENTER", "SYSEXIT",  "SYSRET",  "INT",  "UD",
      "ENDBR",       "IRET",     "VMRUN",    "ENCL",    "SEAM", "XBEGIN",
      "XABORT",      "FAR",      "RDSSP",    "INCSSP",  "WRSS", "WRUSS",
      "SAVEPREVSSP", "RSTORSSP", "SETSSBSY", "CLRSSBSY"};
  static const StringRef SystemNames[] = {"TRAP",    "HLT",      "VMCALL",
                                          "VMMCALL", "VMLAUNCH", "VMRESUME",
                                          "VMFUNC",  "TDCALL",   "UIRET"};
  if (is_contained(SystemNames, Name) ||
      any_of(SystemPrefixes, [&](StringRef P) { return Name.starts_with(P); }))
    return false;
  // Padding, and the fences that hardening passes insert.
  if (Name.starts_with("NOOP") || Name == "LFENCE")
    return false;
  // Memory addressed from %rip.
  if (BC.MIB->hasPCRelOperand(Inst))
    return false;
  // Memory at a fixed address (no base register), or through %fs or %gs
  // (thread-local data).
  if (std::optional<MCPlusBuilder::X86MemOperand> Mem =
          BC.MIB->evaluateX86MemoryOperand(Inst))
    if (Mem->SegRegNum || !Mem->BaseRegNum)
      return false;
  return true;
}

/// AArch64: whether `Inst`, which is not control flow, behaves the same when
/// it runs from the master's address instead of its own.
bool canMoveAArch64(const BinaryContext &BC, const MCInst &Inst) {
  const MCInstrDesc &Desc = BC.MII->get(Inst.getOpcode());
  const StringRef Name = BC.MII->getName(Inst.getOpcode());
  // movprfx belongs to the instruction after it.
  if (Desc.hasUnmodeledSideEffects() || Name.starts_with("MOVPRFX"))
    return false;
  // Addresses made from the pc.
  if (Name == "ADR" || Name == "ADRP")
    return false;
  for (const MCOperandInfo &Op : Desc.operands())
    if (Op.OperandType == MCOI::OPERAND_PCREL)
      return false;
  // Pointer authentication uses sp.
  for (StringRef Prefix :
       {"PAC", "AUT", "XPAC", "RETA", "BRA", "BLRA", "ERETA", "LDRA"})
    if (Name.starts_with(Prefix))
      return false;
  return true;
}

/// The key of `Inst`, and its size in `Size`, or "" if it must stay where it
/// is. `Last` is true for the last instruction of the block. A key is "b" and
/// the encoded bytes, or, for a direct tail call, the key of its target.
std::string keyOf(const BinaryContext &BC, const MCInst &Inst, bool Last,
                  uint32_t &Size) {
  // A call would return into the master, whose unwind info describes another
  // function's frame.
  if (BC.MIB->isCall(Inst) && !BC.MIB->isTailCall(Inst))
    return "";
  // x86-64: also checks the last jump, such as `jmp *x(%rip)`, so it comes
  // before the control-flow check below.
  if (BC.isX86() && !canMoveX86(BC, Inst))
    return "";

  // AArch64 checks only these: its check rejects every pc-relative operand,
  // including the target of `b callee`.
  if (!isControlFlow(BC, Inst)) {
    if (BC.isAArch64() && !canMoveAArch64(BC, Inst))
      return "";
    return bytesKey(BC, Inst, Size);
  }

  // Control flow is allowed only as the last instruction.
  if (!Last || BC.MIB->isConditionalBranch(Inst))
    return "";
  const StringRef Name = BC.MII->getName(Inst.getOpcode());
  // x86-64: `ret`, `ret $n`, an indirect tail jump, or a direct one.
  if (BC.isX86()) {
    if (Name == "RET64" || Name == "RETI64")
      return bytesKey(BC, Inst, Size);
    if (!BC.MIB->isTailCall(Inst))
      return "";
    // BOLT uses JMP32r/JMP32m for indirect tail calls.
    if (Name == "JMP32r" || Name == "JMP32m" || Name == "JMP64r" ||
        Name == "JMP64m" || Name == "JMP64r_NT" || Name == "JMP64m_NT")
      return bytesKey(BC, Inst, Size);
    if (Name == "JMP_1" || Name == "JMP_4") {
      Size = 5; // jmp rel32
      return tailCallKey(BC, Inst);
    }
    return "";
  }
  // AArch64: `ret`, an indirect tail jump (`br`), or a direct one (`b`).
  if (Name == "RET")
    return bytesKey(BC, Inst, Size);
  if (!BC.MIB->isTailCall(Inst))
    return "";
  if (Name == "BR")
    return bytesKey(BC, Inst, Size);
  if (Name == "B") {
    Size = 4;
    return tailCallKey(BC, Inst);
  }
  return "";
}

/// Whether `Inst` addresses memory through %fs or %gs.
bool usesTLSSegment(const BinaryContext &BC, const MCInst &Inst) {
  std::optional<MCPlusBuilder::X86MemOperand> Mem =
      BC.MIB->evaluateX86MemoryOperand(Inst);
  return Mem && Mem->SegRegNum;
}

/// The unwind rules of `BF` at each of its CFI states, written so that the
/// same rules give the same string. State N holds after the CIE and the first
/// N instructions of the FDE. Returns nothing if a rule cannot be compared
/// this way, such as one given by a DWARF expression.
std::vector<std::string> unwindRulesByState(const BinaryFunction &BF) {
  struct Rules {
    int64_t CFAReg = -1;
    int64_t CFAOffset = 0;
    int64_t ArgsSize = 0;
    // For each register: where its value is.
    std::map<unsigned, std::string> Regs;
  };
  Rules Cur;
  std::map<unsigned, std::string> InitialRegs; // As the CIE leaves them.
  std::vector<Rules> Saved;                    // remember_state.
  const auto Apply = [&](const MCCFIInstruction &I) {
    switch (I.getOperation()) {
    case MCCFIInstruction::OpDefCfa:
      Cur.CFAReg = I.getRegister();
      Cur.CFAOffset = I.getOffset();
      return true;
    case MCCFIInstruction::OpDefCfaRegister:
      Cur.CFAReg = I.getRegister();
      return true;
    case MCCFIInstruction::OpDefCfaOffset:
      Cur.CFAOffset = I.getOffset();
      return true;
    case MCCFIInstruction::OpAdjustCfaOffset:
      Cur.CFAOffset += I.getOffset();
      return true;
    case MCCFIInstruction::OpOffset:
      Cur.Regs[I.getRegister()] = "o" + itostr(I.getOffset());
      return true;
    case MCCFIInstruction::OpRelOffset:
      // Relative to the CFA rule in force, so keep that too.
      Cur.Regs[I.getRegister()] = "r" + itostr(I.getOffset()) + "/" +
                                  itostr(Cur.CFAReg) + "+" +
                                  itostr(Cur.CFAOffset);
      return true;
    case MCCFIInstruction::OpValOffset:
      Cur.Regs[I.getRegister()] = "v" + itostr(I.getOffset());
      return true;
    case MCCFIInstruction::OpRegister:
      Cur.Regs[I.getRegister()] = "g" + utostr(I.getRegister2());
      return true;
    case MCCFIInstruction::OpSameValue:
      Cur.Regs[I.getRegister()] = "s";
      return true;
    case MCCFIInstruction::OpUndefined:
      Cur.Regs[I.getRegister()] = "u";
      return true;
    case MCCFIInstruction::OpRestore: {
      auto It = InitialRegs.find(I.getRegister());
      if (It == InitialRegs.end())
        Cur.Regs.erase(I.getRegister());
      else
        Cur.Regs[I.getRegister()] = It->second;
      return true;
    }
    case MCCFIInstruction::OpRememberState:
      Saved.push_back(Cur);
      return true;
    case MCCFIInstruction::OpRestoreState:
      if (Saved.empty())
        return false;
      Cur = Saved.back();
      Saved.pop_back();
      return true;
    case MCCFIInstruction::OpGnuArgsSize:
      Cur.ArgsSize = I.getOffset();
      return true;
    case MCCFIInstruction::OpLabel:
      return true;
    default:
      return false;
    }
  };
  const auto Write = [&] {
    std::string S = itostr(Cur.CFAReg) + "+" + itostr(Cur.CFAOffset) + ";" +
                    itostr(Cur.ArgsSize);
    for (const auto &[Reg, Rule] : Cur.Regs)
      S += ";" + utostr(Reg) + "=" + Rule;
    return S;
  };

  for (auto It = BF.cie_begin(); It != BF.cie_end(); ++It)
    if (!Apply(*It))
      return {};
  InitialRegs = Cur.Regs;
  const BinaryFunction::CFIInstrMapType &FDE = BF.getFDEProgram();
  std::vector<std::string> ByState;
  ByState.reserve(FDE.size() + 1);
  ByState.push_back(Write());
  for (const MCCFIInstruction &I : FDE) {
    if (!Apply(I))
      return {};
    ByState.push_back(Write());
  }
  return ByState;
}

//===----------------------------------------------------------------------===//
// Steps 3 to 5: find the shared endings.
//===----------------------------------------------------------------------===//

/// Whether `A` is a better master than `B`: the block that ran more often, so
/// the hot path stays as it was, then the lower address.
bool shouldPlaceMasterIn(const Candidate &A, const Candidate &B) {
  const uint64_t CountA = A.BB->getKnownExecutionCount();
  const uint64_t CountB = B.BB->getKnownExecutionCount();
  if (CountA != CountB)
    return CountA > CountB;
  return A.BF->getAddress() + A.BB->getInputOffset() <
         B.BF->getAddress() + B.BB->getInputOffset();
}

/// The folds that save bytes, given the size of the jump that replaces an
/// ending.
std::vector<Fold> findFolds(const std::vector<Candidate> &Candidates,
                            uint32_t JumpSize) {
  // Step 3. Each trie node is an ending, read backwards. Node 0 is empty.
  struct Node {
    uint32_t Parent = 0;
    uint32_t Length = 0; // Instructions.
    uint32_t Bytes = 0;
    uint32_t NumBlocks = 0;
    int32_t Best = -1;   // Best master among the blocks that reach it.
    int32_t Master = -1; // Chosen master.
  };
  std::vector<Node> Trie(1);
  DenseMap<std::pair<uint32_t, uint32_t>, uint32_t> Child; // (node, key)
  // The nodes each block reaches, shortest ending first.
  std::vector<std::vector<uint32_t>> Path(Candidates.size());
  for (uint32_t B = 0; B < Candidates.size(); ++B) {
    uint32_t N = 0;
    for (const BlockInst &I : reverse(Candidates[B].Insts)) {
      if (!I.Key)
        break;
      auto [It, Inserted] = Child.try_emplace({N, I.Key}, Trie.size());
      if (Inserted) {
        Node Next;
        Next.Parent = N;
        Next.Length = Trie[N].Length + 1;
        Next.Bytes = Trie[N].Bytes + I.Size;
        Trie.push_back(Next);
      }
      N = It->second;
      ++Trie[N].NumBlocks;
      if (Trie[N].Best < 0 ||
          shouldPlaceMasterIn(Candidates[B], Candidates[Trie[N].Best]))
        Trie[N].Best = B;
      Path[B].push_back(N);
    }
  }

  // Step 4. Longest endings first: the best block of a node that two or more
  // blocks reach becomes its master, and also serves the shorter endings
  // above it that have none.
  std::vector<uint32_t> Order(Trie.size() - 1);
  std::iota(Order.begin(), Order.end(), 1);
  llvm::stable_sort(Order, [&](uint32_t A, uint32_t B) {
    return Trie[A].Length > Trie[B].Length;
  });
  std::vector<bool> IsMaster(Candidates.size(), false);
  for (uint32_t N : Order) {
    if (Trie[N].NumBlocks < 2 || Trie[N].Master >= 0)
      continue;
    const int32_t M = Trie[N].Best;
    IsMaster[M] = true;
    for (uint32_t U = N; U != 0 && Trie[U].Master < 0; U = Trie[U].Parent)
      Trie[U].Master = M;
  }

  // Step 5. Every other block jumps to its longest ending that has a master,
  // if that saves bytes.
  std::vector<Fold> Folds;
  for (uint32_t B = 0; B < Candidates.size(); ++B) {
    if (IsMaster[B])
      continue;
    for (uint32_t N : reverse(Path[B])) {
      if (Trie[N].Master < 0)
        continue;
      if (Trie[N].Bytes > JumpSize)
        Folds.push_back({B, static_cast<uint32_t>(Trie[N].Master),
                         Trie[N].Length, Trie[N].Bytes});
      break;
    }
  }
  return Folds;
}

//===----------------------------------------------------------------------===//
// Changing the code.
//===----------------------------------------------------------------------===//

/// Moves the instructions of `BB` from index `Pos` on into a new block right
/// after it, which `BB` falls through to. Returns the new block.
BinaryBasicBlock *splitBlockAt(BinaryContext &BC, BinaryFunction &BF,
                               BinaryBasicBlock &BB, uint32_t Pos) {
  std::unique_ptr<BinaryBasicBlock> New = BF.createBasicBlock();
  BinaryBasicBlock *Tail = New.get();
  for (auto It = BB.begin() + Pos; It != BB.end(); ++It)
    Tail->addInstruction(*It);
  if (BB.getExecutionCount() != BinaryBasicBlock::COUNT_NO_PROFILE)
    Tail->setExecutionCount(BB.getExecutionCount());
  while (BB.size() > Pos) {
    auto It = BB.begin() + (BB.size() - 1);
    if (BC.MIB->isPseudo(*It))
      BB.erasePseudoInstruction(It);
    else
      BB.eraseInstruction(It);
  }
  BB.moveAllSuccessorsTo(Tail);
  BB.addSuccessor(Tail, BB.getExecutionCount());

  std::vector<std::unique_ptr<BinaryBasicBlock>> NewBlocks;
  NewBlocks.push_back(std::move(New));
  BF.insertBasicBlocks(&BB, std::move(NewBlocks), /*UpdateLayout=*/true,
                       /*UpdateCFIState=*/true,
                       /*RecomputeLandingPads=*/true);
  return Tail;
}

/// Replaces the instructions of `BB` from index `Pos` on with a jump to
/// `Target`.
void replaceWithJump(BinaryContext &BC, BinaryBasicBlock &BB, uint32_t Pos,
                     const MCSymbol *Target) {
  // Keep the CFI after the jump: the next blocks start in the state it ends in.
  std::vector<MCInst> CFI;
  for (auto It = BB.begin() + Pos; It != BB.end(); ++It)
    if (BC.MIB->isPseudo(*It))
      CFI.push_back(*It);
  while (BB.size() > Pos) {
    auto It = BB.begin() + (BB.size() - 1);
    if (BC.MIB->isPseudo(*It))
      BB.erasePseudoInstruction(It);
    else
      BB.eraseInstruction(It);
  }
  MCInst Jump;
  BC.MIB->createTailCall(Jump, Target, BC.Ctx.get());
  BB.addInstruction(std::move(Jump));
  for (MCInst &Inst : CFI)
    BB.addInstruction(std::move(Inst));
}

} // namespace

Error DeduBB::runOnFunctions(BinaryContext &BC) {
  if (!BC.isELF() || !(BC.isX86() || BC.isAArch64()))
    return Error::success();
  if (!BC.HasRelocations) {
    BC.outs() << "BOLT-WARNING: DeduBB needs relocations (link with "
                 "--emit-relocs); skipped\n";
    return Error::success();
  }

  // Steps 1 and 2: the blocks that end in a return or a tail call, and the
  // keys of their instructions.
  std::vector<Candidate> Candidates;
  // Each distinct key gets a number from 1; 0 means no key.
  StringMap<uint32_t> KeyIDs;
  // Each distinct set of unwind rules gets a number, which goes in the keys.
  StringMap<uint32_t> RuleIDs;
  uint64_t NoRules = 0;
  for (auto &[Address, BF] : BC.getBinaryFunctions()) {
    // DeduBB adds entry points, so skip functions that already have several.
    if (!shouldOptimize(BF) || !BF.hasCFG() || BF.isPLTFunction() ||
        BF.isFolded() || BF.isFragment() || BF.isMultiEntry())
      continue;
    // pac-ret: BOLT tracks the signing state per instruction; moving code
    // would break it.
    if (BF.containedNegateRAState())
      continue;
    const std::vector<std::string> Rules = unwindRulesByState(BF);
    if (Rules.empty()) {
      ++NoRules;
      continue;
    }

    for (BinaryBasicBlock &BB : BF) {
      if (BB.succ_size() || BB.isLandingPad())
        continue;
      if (opts::DeduBBColdOnly && BB.getKnownExecutionCount())
        continue;

      // Each instruction with its prefix (x86-64) and CFI state.
      std::vector<const MCInst *> Insts, Prefixes;
      std::vector<uint32_t> Positions, States;
      const MCInst *Prefix = nullptr;
      uint32_t PrefixPos = 0;
      int32_t State = BB.getCFIState();
      bool CFISeen = false;
      for (uint32_t P = 0; P < BB.size(); ++P) {
        const MCInst &Inst = *(BB.begin() + P);
        if (BC.MIB->isPseudo(Inst)) {
          CFISeen |= BC.MIB->isCFI(Inst);
          continue;
        }
        if (BC.MIB->isPrefix(Inst)) {
          Prefix = &Inst;
          PrefixPos = P;
          continue;
        }
        if (CFISeen) {
          State = BB.getCFIStateAtInstr(&Inst);
          CFISeen = false;
        }
        Insts.push_back(&Inst);
        Prefixes.push_back(Prefix);
        Positions.push_back(Prefix ? PrefixPos : P);
        States.push_back(State);
        Prefix = nullptr;
      }
      if (Insts.empty())
        continue;
      const MCInst &Last = *Insts.back();
      if (BC.MIB->isConditionalBranch(Last) ||
          !(BC.MIB->isReturn(Last) || BC.MIB->isTailCall(Last)))
        continue;

      Candidate C;
      C.BF = &BF;
      C.BB = &BB;
      for (size_t J = 0; J < Insts.size(); ++J) {
        BlockInst I;
        I.Pos = Positions[J];
        std::string Key;
        uint32_t Size = 0;
        // x86-64: the linker may turn a TLS access into two instructions, one
        // using %fs. Keep the pair together.
        const bool AfterTLS =
            BC.isX86() && J > 0 && usesTLSSegment(BC, *Insts[J - 1]);
        if (!AfterTLS)
          Key = keyOf(BC, *Insts[J], J + 1 == Insts.size(), Size);
        if (!Key.empty() && Prefixes[J]) {
          const std::string PrefixBytes = encodeBytes(BC, *Prefixes[J]);
          Key = PrefixBytes.empty() ? "" : PrefixBytes + Key;
          Size += PrefixBytes.size();
        }
        // The key starts with the unwind rules' number.
        if (!Key.empty()) {
          if (States[J] < 0 || (size_t)States[J] >= Rules.size()) {
            Key.clear();
          } else {
            const uint32_t RuleID =
                RuleIDs.try_emplace(Rules[States[J]], RuleIDs.size())
                    .first->second;
            Key = std::string(reinterpret_cast<const char *>(&RuleID),
                              sizeof(RuleID)) +
                  Key;
          }
        }
        if (!Key.empty()) {
          I.Size = Size;
          I.Key = KeyIDs.try_emplace(Key, KeyIDs.size() + 1).first->second;
        }
        C.Insts.push_back(I);
      }
      Candidates.push_back(std::move(C));
    }
  }

  const std::vector<Fold> Folds =
      findFolds(Candidates, BC.isX86() ? /*jmp*/ 5 : /*b*/ 4);

  // Add an entry point where each shared ending starts in its master, in a
  // new block: BOLT patches the old address of an entry block. Shortest
  // endings first, so earlier splits don't move later positions.
  using EndingID = std::pair<uint32_t, uint32_t>; // (master, length)
  std::vector<EndingID> Endings;
  DenseMap<EndingID, const MCSymbol *> EntryOf;
  for (const Fold &F : Folds)
    if (EntryOf.try_emplace({F.Master, F.Length}, nullptr).second)
      Endings.push_back({F.Master, F.Length});
  llvm::sort(Endings, [&](const EndingID &A, const EndingID &B) {
    if (A.second != B.second)
      return A.second < B.second;
    return shouldPlaceMasterIn(Candidates[A.first], Candidates[B.first]);
  });
  for (const EndingID &E : Endings) {
    const Candidate &M = Candidates[E.first];
    const uint32_t Start = M.Insts.size() - E.second;
    BinaryBasicBlock *BB = M.BB;
    if (Start > 0 || M.BB != &M.BF->front())
      BB = splitBlockAt(BC, *M.BF, *M.BB, M.Insts[Start].Pos);
    EntryOf[E] = M.BF->addEntryPoint(*BB);
  }

  uint64_t BytesSaved = 0;
  DenseSet<BinaryFunction *> Changed;
  for (const Fold &F : Folds) {
    const Candidate &C = Candidates[F.Block];
    const uint32_t Start = C.Insts.size() - F.Length;
    replaceWithJump(BC, *C.BB, C.Insts[Start].Pos,
                    EntryOf.lookup({F.Master, F.Length}));
    BytesSaved += F.Bytes - (BC.isX86() ? 5 : 4);
    Changed.insert(C.BF);
  }
  for (BinaryFunction *BF : Changed)
    if (!BF->validateCFG())
      return createFatalBOLTError("BOLT-ERROR: DeduBB: invalid CFG in " +
                                  BF->getPrintName() + "\n");

  BC.outs() << "BOLT-INFO: DeduBB: folded tail-call endings: " << Folds.size()
            << ", masters: " << Endings.size() << ", bytes saved: ~"
            << BytesSaved << "\n";
  if (NoRules)
    BC.outs() << "BOLT-INFO: DeduBB: " << NoRules
              << " functions left alone: unwind rules it cannot compare\n";
  return Error::success();
}
