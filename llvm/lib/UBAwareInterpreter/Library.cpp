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
#include "llvm/Support/raw_ostream.h"

namespace llvm::ubi {

static uint64_t getMaxAlign(const DataLayout &DL, unsigned AS) {
  // Return an alignment of 16 for 64-bit platforms, and 8 for 32-bit ones.
  return DL.getPointerABIAlignment(AS).value() >= 8 ? 16 : 8;
}

Library::Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
                 ExecutorBase &Executor)
    : Ctx(Ctx), Handler(Handler), DL(DL), Executor(Executor) {}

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

AnyValue Library::executeBzero(ArrayRef<AnyValue> Args) {
  AnyValue ZeroByte(APInt(8, 0));
  Executor.executeMemSet(Args[0], ZeroByte, Args[1]);
  return AnyValue();
}

AnyValue Library::executeMemcmp(ArrayRef<AnyValue> Args, Type *RetTy) {
  const unsigned RetBW = RetTy->getIntegerBitWidth();
  auto LenOpt = Args[2].asInteger().tryZExtValue();
  if (!LenOpt) {
    Executor.reportImmediateUB() << "memcmp called with length overflow.";
    return AnyValue::poison();
  }
  const uint64_t Len = *LenOpt;
  if (Len == 0)
    return AnyValue(APInt(RetBW, 0));

  auto [MO1, Off1] = Executor.verifyMemAccess(Args[0].asPointer(), Len,
                                              Align(1), /*IsStore=*/false);
  if (!MO1)
    return AnyValue::poison();
  auto [MO2, Off2] = Executor.verifyMemAccess(Args[1].asPointer(), Len,
                                              Align(1), /*IsStore=*/false);
  if (!MO2)
    return AnyValue::poison();

  if (!Executor.verifyConcreteRead(*MO1, Off1, Len) ||
      !Executor.verifyConcreteRead(*MO2, Off2, Len))
    return AnyValue::poison();

  ArrayRef<Byte> B1 = MO1->getBytes().slice(Off1, Len);
  ArrayRef<Byte> B2 = MO2->getBytes().slice(Off2, Len);
  for (uint64_t I = 0; I != Len; ++I) {
    if (B1[I].Value != B2[I].Value) {
      int64_t Diff =
          static_cast<int64_t>(B1[I].Value) - static_cast<int64_t>(B2[I].Value);
      return AnyValue(APInt(RetBW, static_cast<uint64_t>(Diff),
                            /*isSigned=*/true));
    }
  }
  return AnyValue(APInt(RetBW, 0));
}

AnyValue Library::executeStrlen(ArrayRef<AnyValue> Args, Type *RetTy) {
  auto Str = Executor.readCString(Args[0].asPointer());
  if (!Str)
    return AnyValue::poison();
  return AnyValue(APInt(RetTy->getIntegerBitWidth(), Str->size()));
}

AnyValue Library::executeStrcmp(ArrayRef<AnyValue> Args, Type *RetTy,
                                bool Bounded) {
  const unsigned RetBW = RetTy->getIntegerBitWidth();
  std::optional<uint64_t> MaxLen;
  if (Bounded) {
    MaxLen = Args[2].asInteger().tryZExtValue();
    if (!MaxLen) {
      Executor.reportImmediateUB() << "strncmp called with length overflow.";
      return AnyValue::poison();
    }
    if (*MaxLen == 0)
      return AnyValue(APInt(RetBW, 0));
  }
  auto S1 = Executor.readCString(Args[0].asPointer(), MaxLen);
  if (!S1)
    return AnyValue::poison();
  auto S2 = Executor.readCString(Args[1].asPointer(), MaxLen);
  if (!S2)
    return AnyValue::poison();
  int Cmp = S1->compare(*S2);
  int64_t Res = Cmp < 0 ? -1 : (Cmp > 0 ? 1 : 0);
  return AnyValue(APInt(RetBW, static_cast<uint64_t>(Res), /*isSigned=*/true));
}

AnyValue Library::executeStrcpy(ArrayRef<AnyValue> Args) {
  auto Str = Executor.readCString(Args[1].asPointer());
  if (!Str)
    return AnyValue::poison();
  const uint64_t CopyLen = Str->size() + 1;
  auto [DstMO, DstOff] = Executor.verifyMemAccess(Args[0].asPointer(), CopyLen,
                                                  Align(1), /*IsStore=*/true);
  if (!DstMO)
    return AnyValue::poison();
  Ctx.storeRawBytes(*DstMO, DstOff, Str->c_str(), CopyLen);
  return Args[0];
}

AnyValue Library::executeStrncpy(ArrayRef<AnyValue> Args) {
  auto MaxLenOpt = Args[2].asInteger().tryZExtValue();
  if (!MaxLenOpt) {
    Executor.reportImmediateUB() << "strncpy called with length overflow.";
    return AnyValue::poison();
  }
  const uint64_t N = *MaxLenOpt;
  if (N == 0)
    return Args[0];
  auto Str = Executor.readCString(Args[1].asPointer(), N);
  if (!Str)
    return AnyValue::poison();
  auto [DstMO, DstOff] = Executor.verifyMemAccess(Args[0].asPointer(), N,
                                                  Align(1), /*IsStore=*/true);
  if (!DstMO)
    return AnyValue::poison();
  const uint64_t CopyBytes = std::min<uint64_t>(Str->size(), N);
  if (CopyBytes > 0)
    Ctx.storeRawBytes(*DstMO, DstOff, Str->data(), CopyBytes);
  if (CopyBytes < N)
    fill(DstMO->getBytes().slice(DstOff + CopyBytes, N - CopyBytes),
         Byte::concrete(0));
  return Args[0];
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

std::optional<AnyValue> Library::executeLibcall(LibFunc LF, StringRef Name,
                                                FunctionType *FuncType,
                                                ArrayRef<AnyValue> Args) {
  Type *Type = FuncType->getReturnType();

  unsigned Index = 0;
  for (const AnyValue &Arg : Args) {
    if (Arg.isPoison()) {
      Executor.reportImmediateUB()
          << "Poison argument passed to a library call at argument index "
          << Index << ".";
      return AnyValue::poison();
    }
    ++Index;
  }

  switch (LF) {
  case LibFunc_malloc:
    return executeMalloc(Name, Type, Args, MemAllocKind::Malloc);
  case LibFunc_Znwm:
    return executeMalloc(Name, Type, Args, MemAllocKind::New);
  case LibFunc_Znam:
    return executeMalloc(Name, Type, Args, MemAllocKind::NewArray);

  case LibFunc_calloc:
    return executeCalloc(Name, Type, Args, MemAllocKind::Malloc);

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

  case LibFunc_bzero:
    return executeBzero(Args);

  case LibFunc_memcmp:
    return executeMemcmp(Args, Type);

  case LibFunc_strlen:
    return executeStrlen(Args, Type);

  case LibFunc_strcmp:
    return executeStrcmp(Args, Type, /*Bounded=*/false);

  case LibFunc_strncmp:
    return executeStrcmp(Args, Type, /*Bounded=*/true);

  case LibFunc_strcpy:
    return executeStrcpy(Args);

  case LibFunc_strncpy:
    return executeStrncpy(Args);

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
