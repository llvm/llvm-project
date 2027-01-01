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

/// Return true if the half-open byte ranges `[P1, P1 + Len1)` and
/// `[P2, P2 + Len2)` overlap. Compare raw pointer addresses directly (relying
/// on llubi assigning disjoint global address ranges to distinct
/// MemoryObjects) to avoid an extra verifyMemAccess call just to obtain the
/// MemoryObject after readCString has already validated the source range.
static bool checkOverlap(const Pointer &P1, uint64_t Len1, const Pointer &P2,
                         uint64_t Len2) {
  if (Len1 == 0 || Len2 == 0)
    return false;
  const uint64_t Start1 = P1.address().getZExtValue();
  const uint64_t Start2 = P2.address().getZExtValue();
  return Start1 < Start2 ? (Start2 - Start1) < Len1 : (Start1 - Start2) < Len2;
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
  const uint64_t Len = Args[2].asInteger().getLimitedValue();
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

  // Read all Len bytes with normal load semantics so undef bytes follow
  // UndefValueBehavior and any poison byte propagates poison (matching
  // SimplifyLibCalls lowering of memcmp to load + sub/icmp).
  Type *I8Ty = Type::getInt8Ty(Ctx.getContext());
  std::optional<int> FirstDiff;
  for (uint64_t I = 0; I != Len; ++I) {
    AnyValue V1 = Ctx.load(*MO1, Off1 + I, I8Ty);
    AnyValue V2 = Ctx.load(*MO2, Off2 + I, I8Ty);
    if (V1.isPoison() || V2.isPoison())
      return AnyValue::poison();
    if (!FirstDiff) {
      uint8_t C1 = V1.asInteger().getZExtValue();
      uint8_t C2 = V2.asInteger().getZExtValue();
      if (C1 != C2)
        FirstDiff = static_cast<int>(C1) - static_cast<int>(C2);
    }
  }
  return AnyValue(APInt(RetBW, FirstDiff.value_or(0), /*isSigned=*/true));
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
    MaxLen = Args[2].asInteger().getLimitedValue();
    if (*MaxLen == 0)
      return AnyValue(APInt(RetBW, 0));
  }

  const Pointer &P1 = Args[0].asPointer();
  const Pointer &P2 = Args[1].asPointer();
  const APInt &Addr1 = P1.address();
  const APInt &Addr2 = P2.address();
  Type *I8Ty = Type::getInt8Ty(Ctx.getContext());

  for (uint64_t Offset = 0; !MaxLen || Offset < *MaxLen; ++Offset) {
    auto [MO1, Off1] = Executor.verifyMemAccess(
        P1.getWithNewAddr(Addr1 + Offset), 1, Align(1), /*IsStore=*/false);
    if (!MO1)
      return AnyValue::poison();
    auto [MO2, Off2] = Executor.verifyMemAccess(
        P2.getWithNewAddr(Addr2 + Offset), 1, Align(1), /*IsStore=*/false);
    if (!MO2)
      return AnyValue::poison();

    AnyValue V1 = Ctx.load(*MO1, Off1, I8Ty);
    AnyValue V2 = Ctx.load(*MO2, Off2, I8Ty);
    if (V1.isPoison() || V2.isPoison())
      return AnyValue::poison();

    uint8_t C1 = V1.asInteger().getZExtValue();
    uint8_t C2 = V2.asInteger().getZExtValue();
    if (C1 != C2) {
      int Diff = static_cast<int>(C1) - static_cast<int>(C2);
      return AnyValue(APInt(RetBW, Diff, /*isSigned=*/true));
    }
    if (C1 == 0)
      return AnyValue(APInt(RetBW, 0));
  }
  return AnyValue(APInt(RetBW, 0));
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
  if (checkOverlap(Args[0].asPointer(), CopyLen, Args[1].asPointer(),
                   CopyLen)) {
    Executor.reportImmediateUB()
        << "strcpy with overlapping source and destination.";
    return AnyValue::poison();
  }
  Ctx.storeRawBytes(*DstMO, DstOff, Str->c_str(), CopyLen);
  return Args[0];
}

AnyValue Library::executeStrncpy(ArrayRef<AnyValue> Args) {
  const uint64_t N = Args[2].asInteger().getLimitedValue();
  if (N == 0)
    return Args[0];
  auto Str = Executor.readCString(Args[1].asPointer(), N);
  if (!Str)
    return AnyValue::poison();
  auto [DstMO, DstOff] = Executor.verifyMemAccess(Args[0].asPointer(), N,
                                                  Align(1), /*IsStore=*/true);
  if (!DstMO)
    return AnyValue::poison();
  const uint64_t SrcReadLen = std::min<uint64_t>(Str->size() + 1, N);
  if (checkOverlap(Args[0].asPointer(), N, Args[1].asPointer(), SrcReadLen)) {
    Executor.reportImmediateUB()
        << "strncpy with overlapping source and destination.";
    return AnyValue::poison();
  }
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
