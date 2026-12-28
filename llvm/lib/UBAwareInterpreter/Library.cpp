//===- Library.cpp - Library calls for llubi ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements common libcalls for llubi.
//
//===----------------------------------------------------------------------===//

#include "Library.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

namespace llvm::ubi {

static uint64_t getMaxAlign(const DataLayout &DL, unsigned AS) {
  // Return an alignment of 16 for 64-bit platforms, and 8 for 32-bit ones.
  return DL.getPointerABIAlignment(AS).value() >= 8 ? 16 : 8;
}

/// Return true if \p PtrBW is a byte-sized width in [8, 64], allowing
/// pointer-sized handles (e.g., `pthread_t` / `thrd_t`) to round-trip safely
/// through APInt / uint64_t.
static bool isValidExLibPtrWidth(unsigned PtrBW) {
  return PtrBW >= 8 && PtrBW <= 64 && PtrBW % 8 == 0;
}

namespace {

/// Abstract argument and return type tags for table-driven extended-library
/// prototype matching, mirroring TargetLibraryInfo's private FuncArgTypeID
/// mechanism. Left unscoped inside the anonymous namespace so ExLibFuncs.def
/// entries stay concise.
enum ExLibArgType : uint8_t {
  /// Sentinel terminating unused trailing entries in fixed-size parameter
  /// lists.
  None,
  /// LLVM `void` return type.
  Void,
  /// Target C `int` (`i<IntBW>`).
  Int,
  /// Pointer in address space 0 (`ptr`) or pointer-sized integer (`i<PtrBW>`
  /// where `PtrBW` is a byte-sized width in [8, 64]), used for opaque
  /// pointer-sized handles whose ABI may be either a pointer or an integer.
  PtrOrPtrInt,
  /// Pointer in default address space 0 (`ptr`).
  PtrAS0,
};

/// Declarative descriptor for a single extended library function handled by
/// Library. Adding a new extended function only requires one EXLIB_FUNC entry
/// in ExLibFuncs.def and a case in executeExLibcall().
struct ExLibFuncInfo {
  /// Exact C symbol name matched against Callee.getName().
  StringLiteral Name;
  /// Expected LLVM return type tag.
  ExLibArgType RetType;
  /// Expected LLVM parameter type tags, terminated by ExLibArgType::None.
  ExLibArgType ParamTypes[6];

  /// Return the active prefix of ParamTypes before the first None sentinel.
  ArrayRef<ExLibArgType> params() const {
    return ArrayRef(ParamTypes).take_until([](ExLibArgType Tag) {
      return Tag == ExLibArgType::None;
    });
  }
};

/// Prototype table indexed by static_cast<size_t>(ExLibFunc). Slot 0
/// corresponds to ExLibFunc::NotExLibFunc.
constexpr ExLibFuncInfo ExLibFuncTable[] = {
    {"", Void, {}},
#define EXLIB_FUNC(ENUM, NAME, RET, ...) {NAME, RET, __VA_ARGS__},
#include "ExLibFuncs.def"
};

} // namespace

/// Return true if IR type \p Ty matches abstract extended-library type tag
/// \p Tag for target `int` width \p IntBW and AS0 pointer width \p PtrBW.
static bool matchExLibArgType(ExLibArgType Tag, const Type *Ty, unsigned IntBW,
                              unsigned PtrBW) {
  switch (Tag) {
  case ExLibArgType::Void:
    return Ty->isVoidTy();
  case ExLibArgType::Int:
    return Ty->isIntegerTy(IntBW);
  case ExLibArgType::PtrOrPtrInt:
    return (Ty->isPointerTy() && Ty->getPointerAddressSpace() == 0) ||
           Ty->isIntegerTy(PtrBW);
  case ExLibArgType::PtrAS0:
    return Ty->isPointerTy() && Ty->getPointerAddressSpace() == 0;
  case ExLibArgType::None:
    llvm_unreachable("ExLibArgType::None is only a table sentinel");
  }
  llvm_unreachable("Unhandled ExLibArgType");
}

/// Format an abstract extended-library type tag as an LLVM IR type string for
/// diagnostics.
static void printExLibArgType(raw_ostream &OS, ExLibArgType Tag, unsigned IntBW,
                              unsigned PtrBW) {
  switch (Tag) {
  case ExLibArgType::Void:
    OS << "void";
    return;
  case ExLibArgType::Int:
    OS << 'i' << IntBW;
    return;
  case ExLibArgType::PtrOrPtrInt:
    OS << "ptr|i" << PtrBW;
    return;
  case ExLibArgType::PtrAS0:
    OS << "ptr";
    return;
  case ExLibArgType::None:
    llvm_unreachable("ExLibArgType::None is only a table sentinel");
  }
  llvm_unreachable("Unhandled ExLibArgType");
}

/// Return true if non-variadic \p FT matches the declarative prototype
/// (\p RetTy, \p ParamTys) for target widths \p IntBW and \p PtrBW.
static bool matchExLibSignature(const FunctionType *FT, ExLibArgType RetTy,
                                ArrayRef<ExLibArgType> ParamTys, unsigned IntBW,
                                unsigned PtrBW) {
  auto Matches = [&](ExLibArgType Tag, const Type *Ty) {
    return matchExLibArgType(Tag, Ty, IntBW, PtrBW);
  };
  return !FT->isVarArg() && Matches(RetTy, FT->getReturnType()) &&
         llvm::equal(ParamTys, FT->params(), Matches);
}

/// Format a declarative extended-library prototype (e.g., `i32 (i64, ptr)`) for
/// unsupported-prototype diagnostics.
static void printExLibSignature(raw_ostream &OS, ExLibArgType RetTy,
                                ArrayRef<ExLibArgType> ParamTys, unsigned IntBW,
                                unsigned PtrBW) {
  printExLibArgType(OS, RetTy, IntBW, PtrBW);
  OS << " (";
  interleaveComma(ParamTys, OS, [&](ExLibArgType Tag) {
    printExLibArgType(OS, Tag, IntBW, PtrBW);
  });
  OS << ')';
}

/// Resolve a library callback function pointer (e.g., pthread_create /
/// thrd_create start routine, TSD destructor, or pthread_once init_routine)
/// and verify that it is defined in the module with C calling convention and
/// the expected prototype. Reports immediate UB or an unsupported error and
/// returns nullptr on failure.
static Function *resolveCallback(ExecutorBase &Executor,
                                 const Instruction &CurInst,
                                 const AnyValue &FnPtr, StringRef ApiName,
                                 StringRef Role, ExLibArgType RetTy,
                                 ArrayRef<ExLibArgType> ParamTys) {
  Context &Ctx = Executor.getContext();
  Function *Fn = Ctx.getTargetFunction(FnPtr.asPointer());
  if (!Fn) {
    Executor.reportImmediateUB()
        << "Invalid " << Role << " pointer passed to " << ApiName << ".";
    return nullptr;
  }
  if (Fn->isDeclaration()) {
    Executor.reportError() << "unsupported undefined " << ApiName << " " << Role
                           << " '@" << Fn->getName() << "': " << CurInst;
    return nullptr;
  }
  unsigned IntBW = Executor.getIntSize();
  unsigned PtrBW = Ctx.getDataLayout().getPointerSizeInBits(/*AS=*/0);
  if (Fn->getCallingConv() != CallingConv::C ||
      !matchExLibSignature(Fn->getFunctionType(), RetTy, ParamTys, IntBW,
                           PtrBW)) {
    std::string ExpectedSig;
    raw_string_ostream OS(ExpectedSig);
    printExLibSignature(OS, RetTy, ParamTys, IntBW, PtrBW);
    Executor.reportError() << "unsupported " << ApiName << " " << Role
                           << " ABI/prototype for '@" << Fn->getName()
                           << "' (expected C ABI " << OS.str()
                           << "): " << CurInst;
    return nullptr;
  }
  return Fn;
}

/// Verify that none of \p Args passed to a recognized library call is poison;
/// reports immediate UB and returns false on the first poison argument.
static bool checkNoPoisonArgs(ExecutorBase &Executor, ArrayRef<AnyValue> Args) {
  for (auto [Idx, Arg] : enumerate(Args)) {
    if (Arg.isPoison()) {
      Executor.reportImmediateUB()
          << "Poison argument passed to a library call at argument index "
          << Idx << ".";
      return false;
    }
  }
  return true;
}

Library::Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
                 ExecutorBase &Executor, ThreadRuntime &Threads)
    : Ctx(Ctx), Handler(Handler), DL(DL), Executor(Executor), Threads(Threads) {
}

AnyValue Library::executeMalloc(StringRef Name, Type *Type,
                                ArrayRef<AnyValue> Args,
                                MemAllocKind AllocKind) {
  assert((AllocKind == MemAllocKind::Malloc || AllocKind == MemAllocKind::New ||
          AllocKind == MemAllocKind::NewArray) &&
         "Unexpected MemAllocKind for malloc()/new/new[]");

  const auto &SizeVal = Args[0];

  const uint64_t AllocSize = SizeVal.asInteger().getLimitedValue();
  const unsigned AS = Type->getPointerAddressSpace();

  const IntrusiveRefCntPtr<MemoryObject> Obj =
      Ctx.allocate(AllocSize, getMaxAlign(DL, AS), Name, AS,
                   MemInitKind::Uninitialized, AllocKind);

  if (!Obj) {
    if (AllocKind == MemAllocKind::New || AllocKind == MemAllocKind::NewArray) {
      // FIXME: As llubi doesn't support stack unwinding yet, we report an error
      // when new/new[] fails.
      Executor.reportError() << "Insufficient heap space.";
      return AnyValue::poison();
    }
    return AnyValue::getNullValue(Ctx, Type);
  }

  return Ctx.deriveFromMemoryObject(Obj);
}

AnyValue Library::executeCalloc(StringRef Name, Type *Type,
                                ArrayRef<AnyValue> Args,
                                MemAllocKind AllocKind) {
  assert(AllocKind == MemAllocKind::Malloc &&
         "Unexpected MemAllocKind for calloc()");

  const auto &CountVal = Args[0];
  const auto &SizeVal = Args[1];

  const APInt &Count = CountVal.asInteger();
  const APInt &Size = SizeVal.asInteger();

  bool Overflow = false;
  const APInt AllocSize = Count.umul_ov(Size, Overflow);
  if (Overflow)
    return AnyValue::getNullValue(Ctx, Type);
  const unsigned AS = Type->getPointerAddressSpace();

  const IntrusiveRefCntPtr<MemoryObject> Obj =
      Ctx.allocate(AllocSize.getLimitedValue(), getMaxAlign(DL, AS), Name, AS,
                   MemInitKind::Zeroed, AllocKind);

  if (!Obj)
    return AnyValue::getNullValue(Ctx, Type);

  return Ctx.deriveFromMemoryObject(Obj);
}

AnyValue Library::executeFree(ArrayRef<AnyValue> Args, unsigned AS) {
  const auto &PtrVal = Args[0];

  auto &Ptr = PtrVal.asPointer();
  // no-op when free is called with a null pointer.
  if (Ptr.isNullPtr(AS, DL))
    return AnyValue();

  MemoryObject *Obj = Ctx.checkProvenance(Ptr, [](const Provenance &) {
    // TODO: check nofree
    return true;
  });
  if (!Obj) {
    Executor.reportImmediateUB()
        << "freeing a pointer with nullary provenance.";
    return AnyValue();
  }

  if (Ptr.address() != Obj->getAddress()) {
    SmallString<32> AddrStr;
    Ptr.address().toStringUnsigned(AddrStr, 16);
    Executor.reportImmediateUB()
        << "freeing a pointer that does not point to "
           "the start of an allocation. Pointer address: 0x"
        << AddrStr << ", allocation base: 0x"
        << Twine::utohexstr(Obj->getAddress()) << ".";
    return AnyValue();
  }

  if (Obj->getState() == MemoryObjectState::Freed) {
    Executor.reportImmediateUB()
        << "double-freeing a memory object allocated at 0x"
        << Twine::utohexstr(Obj->getAddress()) << ".";
    return AnyValue();
  }

  if (!Obj->isHeapAllocated()) {
    Executor.reportImmediateUB() << "freeing a non-heap allocation at 0x"
                                 << Twine::utohexstr(Obj->getAddress()) << ".";
    return AnyValue();
  }

  // Currently we don't check for cases where a memory allocated with C
  // allocation family (malloc, calloc, etc.) is freed with a different free
  // function comes from a different family (C++ delete, etc.)

  if (!Ctx.free(*Obj)) {
    Executor.reportImmediateUB() << "freeing an invalid pointer at 0x"
                                 << Twine::utohexstr(Obj->getAddress()) << ".";
    return AnyValue::poison();
  }

  return AnyValue();
}

AnyValue Library::executeMemTransfer(ArrayRef<AnyValue> Args,
                                     Intrinsic::ID IID) {
  const AnyValue &Dest = Args[0];
  Executor.executeMemTransfer(Dest, Args[1], Args[2], IID,
                              /*IsLibCall=*/true);
  return Dest;
}

AnyValue Library::executeMemset(ArrayRef<AnyValue> Args) {
  const AnyValue &Dest = Args[0];
  Executor.executeMemSet(Dest, Args[1], Args[2]);
  return Dest;
}

AnyValue Library::executePuts(ArrayRef<AnyValue> Args) {
  const auto &PtrVal = Args[0];

  const auto StrOpt = Executor.readCString(PtrVal.asPointer());
  if (!StrOpt)
    return AnyValue::poison();

  Handler.onPrint(*StrOpt + "\n");
  return AnyValue(APInt(Executor.getIntSize(), 1));
}

AnyValue Library::executePrintf(ArrayRef<AnyValue> Args) {
  const auto &FormatPtrVal = Args[0];

  const auto FormatStrOpt = Executor.readCString(FormatPtrVal.asPointer());
  if (!FormatStrOpt)
    return AnyValue::poison();

  const std::string &FormatStr = *FormatStrOpt;
  std::string Output;
  raw_string_ostream OS(Output);
  unsigned ArgIndex = 1; // Start from 1 since 0 is the format string.

  for (unsigned I = 0; I < FormatStr.size();) {
    if (FormatStr[I] != '%') {
      OS << FormatStr[I++];
      continue;
    }

    const size_t Start = I++;
    if (I < FormatStr.size() && FormatStr[I] == '%') {
      OS << '%';
      ++I;
      continue;
    }

    while (I < FormatStr.size() &&
           StringRef("-= #0123456789").contains(FormatStr[I]))
      ++I;

    while (I < FormatStr.size() && StringRef("hljzt").contains(FormatStr[I]))
      ++I;

    if (I >= FormatStr.size()) {
      Executor.reportImmediateUB()
          << "Invalid format string in printf: missing conversion specifier.";
      return AnyValue::poison();
    }

    char Specifier = FormatStr[I++];
    std::string CleanChunk = FormatStr.substr(Start, I - Start - 1);
    CleanChunk.erase(
        llvm::remove_if(CleanChunk,
                        [](char C) { return StringRef("hljzt").contains(C); }),
        CleanChunk.end());

    if (ArgIndex >= Args.size()) {
      Executor.reportImmediateUB() << "Not enough arguments provided for the "
                                      "format string. Required argument for '"
                                   << Specifier << "'.";
      return AnyValue::poison();
    }

    const auto &Arg = Args[ArgIndex++];
    if (Arg.isPoison()) {
      Executor.reportImmediateUB()
          << "Poison argument passed to printf for format specifier '"
          << Specifier << "' at argument index " << ArgIndex << ".";
      return AnyValue::poison();
    }

    bool TypeMismatch =
        (StringRef("diuoxXc").contains(Specifier) &&
         !(Arg.isInteger() && (Arg.asInteger().getBitWidth() == 32 ||
                               Arg.asInteger().getBitWidth() == 64))) ||
        (StringRef("fFeEgGaA").contains(Specifier) &&
         !(Arg.isFloat() &&
           &Arg.asFloat().getSemantics() == &APFloat::IEEEdouble())) ||
        (StringRef("nps").contains(Specifier) &&
         !(Arg.isPointer() && Arg.asPointer().address().getBitWidth() <= 64));

    if (TypeMismatch) {
      Executor.reportImmediateUB()
          << "Argument type mismatch in printf for format specifier '"
          << Specifier << "' at argument index " << (ArgIndex - 1) << ".";
      return AnyValue::poison();
    }

    switch (Specifier) {
    case 'd':
    case 'i': {
      std::string HostFmt = CleanChunk + "ll" + Specifier;
      OS << format(HostFmt.c_str(),
                   static_cast<long long>(Arg.asInteger().getSExtValue()));
      break;
    }
    case 'u':
    case 'o':
    case 'x':
    case 'X': {
      // FIXME: The format specifiers "b" and "B" are not implemented here
      // since currently MSVC doesn't support it.
      std::string HostFmt = CleanChunk + "ll" + Specifier;
      OS << format(HostFmt.c_str(), static_cast<unsigned long long>(
                                        Arg.asInteger().getZExtValue()));
      break;
    }
    case 'c': {
      std::string HostFmt = CleanChunk + Specifier;
      OS << format(HostFmt.c_str(),
                   static_cast<int>(Arg.asInteger().getZExtValue()));
      break;
    }
    case 'f':
    case 'F':
    case 'e':
    case 'E':
    case 'g':
    case 'G':
    case 'a':
    case 'A': {
      std::string HostFmt = CleanChunk + Specifier;
      OS << format(HostFmt.c_str(), Arg.asFloat().convertToDouble());
      break;
    }
    case 'n': {
      OS.flush();
      Executor.store(Arg, Align(4), AnyValue(APInt(32, Output.size())),
                     Type::getInt32Ty(Ctx.getContext()));
      break;
    }
    case 'p': {
      std::string HostFmt = CleanChunk + "llx";
      OS << "0x"
         << format(HostFmt.c_str(),
                   static_cast<unsigned long long>(
                       Arg.asPointer().address().getZExtValue()));
      break;
    }
    case 's': {
      auto StrOpt = Executor.readCString(Arg.asPointer());
      if (!StrOpt)
        return AnyValue::poison();
      std::string HostFmt = CleanChunk + "s";
      OS << format(HostFmt.c_str(), StrOpt->c_str());
      break;
    }
    default:
      Executor.reportImmediateUB()
          << "Unknown or unsupported format specifier '" << Specifier
          << "' in printf.";
      return AnyValue::poison();
    }
  }

  OS.flush();
  Handler.onPrint(Output);
  return AnyValue(APInt(Executor.getIntSize(), Output.size()));
}

AnyValue Library::executeExit(ArrayRef<AnyValue> Args) {
  const auto &RetCodeVal = Args[0];

  Executor.requestProgramExit(ProgramExitInfo::ProgramExitKind::Exited,
                              RetCodeVal.asInteger().getZExtValue());
  return AnyValue();
}

AnyValue Library::executeAbort() {
  Executor.requestProgramExit(ProgramExitInfo::ProgramExitKind::Aborted);
  return AnyValue();
}

AnyValue Library::executeTerminate() {
  Executor.requestProgramExit(ProgramExitInfo::ProgramExitKind::Terminated);
  return AnyValue();
}

ExLibFunc Library::getExLibFunc(const Function &Callee) {
  ExLibFunc EF = StringSwitch<ExLibFunc>(Callee.getName())
#define EXLIB_FUNC(ENUM, NAME, RET, ...) .Case(NAME, ExLibFunc::ENUM)
#include "ExLibFuncs.def"
                     .Default(ExLibFunc::NotExLibFunc);
  if (EF == ExLibFunc::NotExLibFunc)
    return ExLibFunc::NotExLibFunc;

  const ExLibFuncInfo &Info = ExLibFuncTable[static_cast<size_t>(EF)];
  // Unlike TLI LibFuncs validated by TargetLibraryInfo::getLibFunc(), extended
  // library declarations are not in TargetLibraryInfo.td, so validate the
  // function signature against ExLibFuncTable here before indexing Args.
  unsigned IntBW = Executor.getIntSize();
  unsigned PtrBW = DL.getPointerSizeInBits(/*AS=*/0);
  if (isValidExLibPtrWidth(PtrBW) &&
      matchExLibSignature(Callee.getFunctionType(), Info.RetType, Info.params(),
                          IntBW, PtrBW))
    return EF;

  std::string ExpectedSig;
  raw_string_ostream OS(ExpectedSig);
  printExLibSignature(OS, Info.RetType, Info.params(), IntBW, PtrBW);
  Executor.reportError() << "unsupported " << Info.Name
                         << " prototype (expected " << OS.str()
                         << "): " << getCurrentInst();
  return ExLibFunc::NotExLibFunc;
}

AnyValue Library::executePthreadCreate(ArrayRef<AnyValue> Args) {
  // Args layout: [0]=pthread_t *thread, [1]=const pthread_attr_t *attr,
  // [2]=void *(*start_routine)(void *), [3]=void *arg.
  // Non-default thread attributes (e.g., PTHREAD_CREATE_DETACHED, custom stack
  // sizes) are not modeled yet; require a null attr pointer.
  if (!Args[1].asPointer().isNullPtr(/*AS=*/0, DL)) {
    Executor.reportError() << "unsupported non-null pthread_create attributes: "
                           << getCurrentInst();
    return AnyValue();
  }

  Function *StartFn = resolveCallback(
      Executor, getCurrentInst(), Args[2], "pthread_create", "start routine",
      ExLibArgType::PtrAS0, {ExLibArgType::PtrAS0});
  if (!StartFn)
    return AnyValue();

  if (!Threads.spawnThread(Args[0], *StartFn, Args[3]))
    return AnyValue();

  // POSIX pthread_create returns 0 on success.
  return AnyValue(APInt(Executor.getIntSize(), 0));
}

/// Extract an opaque thread handle encoded as either a pointer-sized integer
/// or a provenance-free AS0 pointer. Returns std::nullopt if a pointer argument
/// carries provenance of a real memory object.
static std::optional<uint64_t> extractThreadHandle(const AnyValue &Val) {
  if (Val.isPointer()) {
    const Pointer &Ptr = Val.asPointer();
    if (Ptr.provenance().getMemoryObject())
      return std::nullopt;
    return Ptr.address().getZExtValue();
  }
  return Val.asInteger().getZExtValue();
}

std::optional<AnyValue> Library::executePthreadJoin(ArrayRef<AnyValue> Args) {
  // Args layout: [0]=pthread_t thread, [1]=void **retval.
  // Writing back the child's return pointer via retval is not modeled yet;
  // require a null output pointer.
  if (!Args[1].asPointer().isNullPtr(/*AS=*/0, DL)) {
    Executor.reportError()
        << "unsupported non-null pthread_join output pointer: "
        << getCurrentInst();
    return std::nullopt;
  }

  // Safe because getExLibFunc() bounds PtrBW <= 64.
  std::optional<uint64_t> TargetHandle = extractThreadHandle(Args[0]);
  if (!TargetHandle) {
    Executor.reportError() << "invalid pthread_join on non-handle pointer: "
                           << getCurrentInst();
    return std::nullopt;
  }
  return Threads.joinThread(*TargetHandle);
}

std::optional<AnyValue> Library::executeExLibcall(ExLibFunc EF,
                                                  ArrayRef<AnyValue> Args) {
  switch (EF) {
  // POSIX Threading and Synchronization Functions
  case ExLibFunc::PthreadCreate:
    return executePthreadCreate(Args);
  case ExLibFunc::PthreadJoin:
    return executePthreadJoin(Args);
  case ExLibFunc::NotExLibFunc:
    llvm_unreachable("Expected a recognized ExLibFunc");
  }
  llvm_unreachable("Unhandled ExLibFunc");
}

std::optional<AnyValue> Library::executeTLILibcall(LibFunc LF, StringRef Name,
                                                   FunctionType *FuncType,
                                                   ArrayRef<AnyValue> Args) {
  Type *RetTy = FuncType->getReturnType();

  switch (LF) {
  case LibFunc_malloc:
    return executeMalloc(Name, RetTy, Args, MemAllocKind::Malloc);
  case LibFunc_Znwm:
    return executeMalloc(Name, RetTy, Args, MemAllocKind::New);
  case LibFunc_Znam:
    return executeMalloc(Name, RetTy, Args, MemAllocKind::NewArray);
  case LibFunc_calloc:
    return executeCalloc(Name, RetTy, Args, MemAllocKind::Malloc);
  case LibFunc_free:
  case LibFunc_ZdaPv:
  case LibFunc_ZdlPv:
    return executeFree(Args,
                       FuncType->getParamType(0)->getPointerAddressSpace());
  case LibFunc_memcpy:
    return executeMemTransfer(Args, Intrinsic::memcpy);
  case LibFunc_memmove:
    return executeMemTransfer(Args, Intrinsic::memmove);
  case LibFunc_memset:
    return executeMemset(Args);
  case LibFunc_puts:
    return executePuts(Args);
  case LibFunc_printf:
    return executePrintf(Args);
  case LibFunc_exit:
    return executeExit(Args);
  case LibFunc_abort:
    return executeAbort();
  case LibFunc_terminate:
    return executeTerminate();
  default:
    return std::nullopt;
  }
}

bool Library::executeLibcall(const Function &Callee, StringRef Name,
                             ArrayRef<AnyValue> Args,
                             std::optional<AnyValue> &Result) {
  Result = std::nullopt;
  // 1. Identify and validate Callee as either a TargetLibraryInfo LibFunc or a
  //    modeled ExLibFunc (threading, synchronization, and C++ runtime ABI
  //    primitives are not listed in TargetLibraryInfo.td).
  assert(Executor.CurrentFrame && "Expected an active frame for TLI lookup.");
  LibFunc LF = Executor.CurrentFrame->TLI.getLibFunc(Callee);
  ExLibFunc EF =
      LF == NotLibFunc ? getExLibFunc(Callee) : ExLibFunc::NotExLibFunc;
  if (Executor.hasProgramExited())
    return true;
  if (LF == NotLibFunc && EF == ExLibFunc::NotExLibFunc)
    return false;

  // 2. Reject poison arguments uniformly for every recognized library call
  //    before dispatching to either ExLibFunc or TLI handlers.
  if (!checkNoPoisonArgs(Executor, Args))
    return true;

  // 3. Dispatch modeled ExLibFuncs (blocking primitives return std::nullopt
  //    after suspending the active frame via ThreadRuntime).
  if (EF != ExLibFunc::NotExLibFunc) {
    Result = executeExLibcall(EF, Args);
    return true;
  }

  // 4. Dispatch TLI heap and libc/C++ libcalls.
  Result = executeTLILibcall(LF, Name, Callee.getFunctionType(), Args);
  return Result.has_value();
}
} // namespace llvm::ubi
