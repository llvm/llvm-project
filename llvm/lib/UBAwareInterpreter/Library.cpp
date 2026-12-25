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
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace llvm::ubi {

static uint64_t getMaxAlign(const DataLayout &DL, unsigned AS) {
  // Return an alignment of 16 for 64-bit platforms, and 8 for 32-bit ones.
  return DL.getPointerABIAlignment(AS).value() >= 8 ? 16 : 8;
}

static std::optional<unsigned> findArgWithAttr(const CallBase &CB,
                                               Attribute::AttrKind Kind) {
  for (unsigned I = 0, E = CB.arg_size(); I < E; ++I)
    if (CB.paramHasAttr(I, Kind))
      return I;
  return std::nullopt;
}

static bool checkNoPoisonArg(ExecutorBase &Executor, const AnyValue &Arg,
                             unsigned Idx) {
  if (!Arg.isPoison())
    return true;
  Executor.reportImmediateUB()
      << "Poison argument passed to a library call at argument index " << Idx
      << ".";
  return false;
}

static bool checkNoPoisonArgs(ExecutorBase &Executor, ArrayRef<AnyValue> Args) {
  for (auto [Idx, Arg] : enumerate(Args))
    if (!checkNoPoisonArg(Executor, Arg, Idx))
      return false;
  return true;
}

Library::Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
                 ExecutorBase &Executor)
    : Ctx(Ctx), Handler(Handler), DL(DL), Executor(Executor) {}

AnyValue Library::executeAlloc(StringRef Name, Type *RetTy,
                               std::optional<uint64_t> AllocSize,
                               uint64_t Alignment, MemInitKind InitKind,
                               bool NonNull) {
  const unsigned AS = RetTy->getPointerAddressSpace();
  const IntrusiveRefCntPtr<MemoryObject> Obj =
      AllocSize ? Ctx.allocate(*AllocSize, Alignment, Name, AS, InitKind,
                               MemAllocKind::Heap)
                : nullptr;

  if (!Obj) {
    if (NonNull) {
      // FIXME: As llubi doesn't support stack unwinding yet, we report an error
      // when a non-null allocator (e.g. throwing operator new) fails.
      Executor.reportError() << "Insufficient heap space.";
      return AnyValue::poison();
    }
    return AnyValue::getNullValue(Ctx, RetTy);
  }

  return Ctx.deriveFromMemoryObject(Obj);
}

AnyValue Library::executeMalloc(StringRef Name, Type *Type,
                                ArrayRef<AnyValue> Args) {
  const uint64_t AllocSize = Args[0].asInteger().getLimitedValue();
  const unsigned AS = Type->getPointerAddressSpace();
  return executeAlloc(Name, Type, AllocSize, getMaxAlign(DL, AS),
                      MemInitKind::Uninitialized, /*NonNull=*/false);
}

AnyValue Library::executeCalloc(StringRef Name, Type *Type,
                                ArrayRef<AnyValue> Args) {
  const APInt &Count = Args[0].asInteger();
  const APInt &Size = Args[1].asInteger();

  bool Overflow = false;
  const APInt AllocSize = Count.umul_ov(Size, Overflow);
  if (Overflow)
    return AnyValue::getNullValue(Ctx, Type);
  const unsigned AS = Type->getPointerAddressSpace();

  return executeAlloc(Name, Type, AllocSize.getLimitedValue(),
                      getMaxAlign(DL, AS), MemInitKind::Zeroed,
                      /*NonNull=*/false);
}

AnyValue Library::executeFree(const AnyValue &PtrVal, unsigned AS) {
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

std::optional<AnyValue> Library::executeAllocatorCall(const CallBase &CB,
                                                      ArrayRef<AnyValue> Args) {
  Attribute AllocKindAttr = CB.getFnAttr(Attribute::AllocKind);
  if (!AllocKindAttr.isValid())
    return std::nullopt;

  AllocFnKind Kind = AllocKindAttr.getAllocKind();
  Type *RetTy = CB.getType();

  // Handle free-like allocators (allockind("free")).
  if ((Kind & AllocFnKind::Free) != AllocFnKind::Unknown) {
    std::optional<unsigned> PtrIdx =
        findArgWithAttr(CB, Attribute::AllocatedPointer);
    if (!PtrIdx)
      return std::nullopt;
    if (!checkNoPoisonArg(Executor, Args[*PtrIdx], *PtrIdx))
      return AnyValue::poison();

    unsigned PtrAS =
        CB.getArgOperand(*PtrIdx)->getType()->getPointerAddressSpace();
    AnyValue Res = executeFree(Args[*PtrIdx], PtrAS);
    // Per LangRef, an allockind("free") function returning an integer must
    // return 0 when freeing an allocation from a matching alloc-family.
    return RetTy->isIntegerTy() ? AnyValue::getNullValue(Ctx, RetTy) : Res;
  }

  // Handle alloc-like allocators (allockind("alloc")).
  if ((Kind & AllocFnKind::Alloc) == AllocFnKind::Unknown ||
      !RetTy->isPointerTy())
    return std::nullopt;

  // Require explicit initialization semantics and allocsize so functions like
  // strdup/pvalloc are not misclassified as generic allocators.
  bool IsZeroed = (Kind & AllocFnKind::Zeroed) != AllocFnKind::Unknown;
  bool IsUninit = (Kind & AllocFnKind::Uninitialized) != AllocFnKind::Unknown;
  if (!IsZeroed && !IsUninit)
    return std::nullopt;

  Attribute AllocSizeAttr = CB.getFnAttr(Attribute::AllocSize);
  if (!AllocSizeAttr.isValid())
    return std::nullopt;
  auto [ElemIdx, NumIdx] = AllocSizeAttr.getAllocSizeArgs();

  std::optional<unsigned> AlignIdx = findArgWithAttr(CB, Attribute::AllocAlign);
  if ((Kind & AllocFnKind::Aligned) != AllocFnKind::Unknown && !AlignIdx)
    return std::nullopt;

  if (!checkNoPoisonArg(Executor, Args[ElemIdx], ElemIdx) ||
      (NumIdx && !checkNoPoisonArg(Executor, Args[*NumIdx], *NumIdx)) ||
      (AlignIdx && !checkNoPoisonArg(Executor, Args[*AlignIdx], *AlignIdx)))
    return AnyValue::poison();

  unsigned RetAS = RetTy->getPointerAddressSpace();
  uint64_t Alignment = getMaxAlign(DL, RetAS);
  if (AlignIdx) {
    std::optional<uint64_t> ExplicitAlign =
        Args[*AlignIdx].asInteger().tryZExtValue();
    // Per LangRef, invalid (e.g. non-power-of-two) allocalign arguments are
    // permitted so long as the returned pointer is null. If the call/callee
    // carries nonnull (+ noundef), return-attribute handling turns this null
    // into poison / immediate UB.
    if (!ExplicitAlign || !isPowerOf2_64(*ExplicitAlign))
      return AnyValue::getNullValue(Ctx, RetTy);
    Alignment = *ExplicitAlign;
  }
  if (MaybeAlign RetAlign = CB.getRetAlign())
    Alignment = std::max(Alignment, RetAlign->value());

  const APInt &Elem = Args[ElemIdx].asInteger();
  std::optional<uint64_t> AllocSize;
  if (!NumIdx) {
    AllocSize = Elem.getLimitedValue();
  } else {
    const APInt &Num = Args[*NumIdx].asInteger();
    unsigned Width = std::max(
        {Elem.getBitWidth(), Num.getBitWidth(), DL.getIndexSizeInBits(RetAS)});
    bool Overflow = false;
    APInt Product = Elem.zext(Width).umul_ov(Num.zext(Width), Overflow);
    if (!Overflow)
      AllocSize = Product.getLimitedValue();
  }

  return executeAlloc(CB.getName(), RetTy, AllocSize, Alignment,
                      IsZeroed ? MemInitKind::Zeroed
                               : MemInitKind::Uninitialized,
                      CB.hasRetAttr(Attribute::NonNull));
}

std::optional<AnyValue> Library::executeLibcall(LibFunc LF, StringRef Name,
                                                FunctionType *FuncType,
                                                ArrayRef<AnyValue> Args) {
  Type *Type = FuncType->getReturnType();

  if (!checkNoPoisonArgs(Executor, Args))
    return AnyValue::poison();

  switch (LF) {
  // Retain TLI fallbacks for C malloc/calloc/free: unlike C++ replaceable
  // operator new/delete (which emit allockind/allocsize/allocptr/alloc-family
  // directly in the Clang frontend since Clang 24), Clang does not emit
  // allocator attributes for C malloc/calloc/free at -O0 without running
  // InferFunctionAttrs.
  case LibFunc_malloc:
    return executeMalloc(Name, Type, Args);

  case LibFunc_calloc:
    return executeCalloc(Name, Type, Args);

  case LibFunc_free:
    return executeFree(Args[0],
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
} // namespace llvm::ubi
