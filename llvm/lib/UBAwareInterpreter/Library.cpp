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

Library::Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
                 ExecutorBase &Executor)
    : Ctx(Ctx), Handler(Handler), DL(DL), Executor(Executor) {}

namespace {

/// Categorizes heap allocation and deallocation libcalls by their behavioral
/// traits (allocation family, initialization, alignment source, and OOM
/// policy).
enum class HeapLibFuncKind {
  /// Not a recognized heap allocation or deallocation libcall.
  None,
  /// C `malloc(size)`: uninitialized memory, default alignment, returns null on
  /// OOM (`MemAllocKind::Malloc`).
  Malloc,
  /// C `calloc(count, size)`: zero-initialized memory with `count * size`
  /// overflow check, default alignment, returns null on overflow or OOM
  /// (`MemAllocKind::Malloc`).
  Calloc,
  /// C++ `operator new(size)`: uninitialized memory, default alignment,
  /// throwing (reports an error on OOM; `MemAllocKind::New`).
  New,
  /// C++ `operator new(size, nothrow)`: uninitialized memory, default
  /// alignment, returns null on OOM (`MemAllocKind::New`).
  NewNoThrow,
  /// C++17 `operator new(size, align_val_t)`: uninitialized memory, explicit
  /// power-of-two alignment from `Args[1]`, throwing (reports an error on OOM;
  /// `MemAllocKind::New`).
  NewAligned,
  /// C++17 `operator new(size, align_val_t, nothrow)`: uninitialized memory,
  /// explicit power-of-two alignment from `Args[1]`, returns null on OOM
  /// (`MemAllocKind::New`).
  NewAlignedNoThrow,
  /// C++ `operator new[](size)`: array allocation, uninitialized memory,
  /// default alignment, throwing (reports an error on OOM;
  /// `MemAllocKind::NewArray`).
  NewArray,
  /// C++ `operator new[](size, nothrow)`: array allocation, uninitialized
  /// memory, default alignment, returns null on OOM (`MemAllocKind::NewArray`).
  NewArrayNoThrow,
  /// C++17 `operator new[](size, align_val_t)`: array allocation, uninitialized
  /// memory, explicit power-of-two alignment from `Args[1]`, throwing (reports
  /// an error on OOM; `MemAllocKind::NewArray`).
  NewArrayAligned,
  /// C++17 `operator new[](size, align_val_t, nothrow)`: array allocation,
  /// uninitialized memory, explicit power-of-two alignment from `Args[1]`,
  /// returns null on OOM (`MemAllocKind::NewArray`).
  NewArrayAlignedNoThrow,
  /// C `free` and C++ `operator delete` / `operator delete[]` (unsized, sized,
  /// aligned, and `nothrow` overloads): null pointer is a no-op; otherwise
  /// deallocates a live heap object at its base address.
  Free,
};

/// Classify heap allocation and deallocation libcalls handled by Library.
/// Serves as the single source of truth for both dispatch and classification.
HeapLibFuncKind classifyHeapLibFunc(LibFunc LF) {
  switch (LF) {
  case LibFunc_malloc:
    return HeapLibFuncKind::Malloc;
  case LibFunc_calloc:
    return HeapLibFuncKind::Calloc;

  // Standard C++ operator new (throwing, default alignment).
  // void *operator new(unsigned long)
  case LibFunc_Znwm:
  // void *operator new(unsigned int)
  case LibFunc_Znwj:
  // void *operator new(unsigned long long) [MSVC]
  case LibFunc_msvc_new_longlong:
  // void *operator new(unsigned int) [MSVC]
  case LibFunc_msvc_new_int:
    return HeapLibFuncKind::New;

  // Standard C++ operator new (nothrow, default alignment).
  // void *operator new(unsigned long, const std::nothrow_t&)
  case LibFunc_ZnwmRKSt9nothrow_t:
  // void *operator new(unsigned int, const std::nothrow_t&)
  case LibFunc_ZnwjRKSt9nothrow_t:
  // void *operator new(unsigned long long, const std::nothrow_t&) [MSVC]
  case LibFunc_msvc_new_longlong_nothrow:
  // void *operator new(unsigned int, const std::nothrow_t&) [MSVC]
  case LibFunc_msvc_new_int_nothrow:
    return HeapLibFuncKind::NewNoThrow;

  // Standard C++17 aligned operator new (throwing).
  // void *operator new(unsigned long, std::align_val_t)
  case LibFunc_ZnwmSt11align_val_t:
  // void *operator new(unsigned int, std::align_val_t)
  case LibFunc_ZnwjSt11align_val_t:
    return HeapLibFuncKind::NewAligned;

  // Standard C++17 aligned operator new (nothrow).
  // void *operator new(unsigned long, std::align_val_t, const std::nothrow_t&)
  case LibFunc_ZnwmSt11align_val_tRKSt9nothrow_t:
  // void *operator new(unsigned int, std::align_val_t, const std::nothrow_t&)
  case LibFunc_ZnwjSt11align_val_tRKSt9nothrow_t:
    return HeapLibFuncKind::NewAlignedNoThrow;

  // Standard C++ operator new[] (throwing, default alignment).
  // void *operator new[](unsigned long)
  case LibFunc_Znam:
  // void *operator new[](unsigned int)
  case LibFunc_Znaj:
  // void *operator new[](unsigned long long) [MSVC]
  case LibFunc_msvc_new_array_longlong:
  // void *operator new[](unsigned int) [MSVC]
  case LibFunc_msvc_new_array_int:
    return HeapLibFuncKind::NewArray;

  // Standard C++ operator new[] (nothrow, default alignment).
  // void *operator new[](unsigned long, const std::nothrow_t&)
  case LibFunc_ZnamRKSt9nothrow_t:
  // void *operator new[](unsigned int, const std::nothrow_t&)
  case LibFunc_ZnajRKSt9nothrow_t:
  // void *operator new[](unsigned long long, const std::nothrow_t&) [MSVC]
  case LibFunc_msvc_new_array_longlong_nothrow:
  // void *operator new[](unsigned int, const std::nothrow_t&) [MSVC]
  case LibFunc_msvc_new_array_int_nothrow:
    return HeapLibFuncKind::NewArrayNoThrow;

  // Standard C++17 aligned operator new[] (throwing).
  // void *operator new[](unsigned long, std::align_val_t)
  case LibFunc_ZnamSt11align_val_t:
  // void *operator new[](unsigned int, std::align_val_t)
  case LibFunc_ZnajSt11align_val_t:
    return HeapLibFuncKind::NewArrayAligned;

  // Standard C++17 aligned operator new[] (nothrow).
  // void *operator new[](unsigned long, std::align_val_t,
  //                      const std::nothrow_t&)
  case LibFunc_ZnamSt11align_val_tRKSt9nothrow_t:
  // void *operator new[](unsigned int, std::align_val_t, const std::nothrow_t&)
  case LibFunc_ZnajSt11align_val_tRKSt9nothrow_t:
    return HeapLibFuncKind::NewArrayAlignedNoThrow;

  // TODO: Check for UB when the size (or alignment/allocation family) passed
  // to operator delete/delete[] mismatches the corresponding operator
  // new/new[].
  case LibFunc_free:
  // Itanium C++ ABI operator delete[] overloads.
  // void operator delete[](void*)
  case LibFunc_ZdaPv:
  // void operator delete[](void*, const std::nothrow_t&)
  case LibFunc_ZdaPvRKSt9nothrow_t:
  // void operator delete[](void*, std::align_val_t)
  case LibFunc_ZdaPvSt11align_val_t:
  // void operator delete[](void*, std::align_val_t, const std::nothrow_t&)
  case LibFunc_ZdaPvSt11align_val_tRKSt9nothrow_t:
  // void operator delete[](void*, unsigned int)
  case LibFunc_ZdaPvj:
  // void operator delete[](void*, unsigned int, std::align_val_t)
  case LibFunc_ZdaPvjSt11align_val_t:
  // void operator delete[](void*, unsigned long)
  case LibFunc_ZdaPvm:
  // void operator delete[](void*, unsigned long, std::align_val_t)
  case LibFunc_ZdaPvmSt11align_val_t:
  // Itanium C++ ABI operator delete overloads.
  // void operator delete(void*)
  case LibFunc_ZdlPv:
  // void operator delete(void*, const std::nothrow_t&)
  case LibFunc_ZdlPvRKSt9nothrow_t:
  // void operator delete(void*, std::align_val_t)
  case LibFunc_ZdlPvSt11align_val_t:
  // void operator delete(void*, std::align_val_t, const std::nothrow_t&)
  case LibFunc_ZdlPvSt11align_val_tRKSt9nothrow_t:
  // void operator delete(void*, unsigned int)
  case LibFunc_ZdlPvj:
  // void operator delete(void*, unsigned int, std::align_val_t)
  case LibFunc_ZdlPvjSt11align_val_t:
  // void operator delete(void*, unsigned long)
  case LibFunc_ZdlPvm:
  // void operator delete(void*, unsigned long, std::align_val_t)
  case LibFunc_ZdlPvmSt11align_val_t:
  // MSVC C++ ABI operator delete / delete[] overloads.
  // void operator delete(void*) [32-bit]
  case LibFunc_msvc_delete_ptr32:
  // void operator delete(void*, const std::nothrow_t&) [32-bit]
  case LibFunc_msvc_delete_ptr32_nothrow:
  // void operator delete(void*, unsigned int) [32-bit]
  case LibFunc_msvc_delete_ptr32_int:
  // void operator delete(void*) [64-bit]
  case LibFunc_msvc_delete_ptr64:
  // void operator delete(void*, const std::nothrow_t&) [64-bit]
  case LibFunc_msvc_delete_ptr64_nothrow:
  // void operator delete(void*, unsigned long long) [64-bit]
  case LibFunc_msvc_delete_ptr64_longlong:
  // void operator delete[](void*) [32-bit]
  case LibFunc_msvc_delete_array_ptr32:
  // void operator delete[](void*, const std::nothrow_t&) [32-bit]
  case LibFunc_msvc_delete_array_ptr32_nothrow:
  // void operator delete[](void*, unsigned int) [32-bit]
  case LibFunc_msvc_delete_array_ptr32_int:
  // void operator delete[](void*) [64-bit]
  case LibFunc_msvc_delete_array_ptr64:
  // void operator delete[](void*, const std::nothrow_t&) [64-bit]
  case LibFunc_msvc_delete_array_ptr64_nothrow:
  // void operator delete[](void*, unsigned long long) [64-bit]
  case LibFunc_msvc_delete_array_ptr64_longlong:
    return HeapLibFuncKind::Free;

  default:
    return HeapLibFuncKind::None;
  }
}

} // namespace

bool Library::isHeapAllocLibFunc(LibFunc LF) {
  HeapLibFuncKind Kind = classifyHeapLibFunc(LF);
  return Kind != HeapLibFuncKind::None && Kind != HeapLibFuncKind::Free;
}

bool Library::isHeapFreeLibFunc(LibFunc LF) {
  return classifyHeapLibFunc(LF) == HeapLibFuncKind::Free;
}

AnyValue Library::executeMalloc(StringRef Name, Type *Type,
                                ArrayRef<AnyValue> Args, MemAllocKind AllocKind,
                                bool NoThrow, bool HasExplicitAlign) {
  assert((AllocKind == MemAllocKind::Malloc || AllocKind == MemAllocKind::New ||
          AllocKind == MemAllocKind::NewArray) &&
         "Unexpected MemAllocKind for malloc()/new/new[]");

  const auto &SizeVal = Args[0];

  const uint64_t AllocSize = SizeVal.asInteger().getLimitedValue();
  const unsigned AS = Type->getPointerAddressSpace();

  uint64_t Alignment = getMaxAlign(DL, AS);
  if (HasExplicitAlign) {
    assert(Args.size() >= 2 && "Expected alignment argument for aligned new");
    // Per C++17 [basic.align] / [new.delete.single], std::align_val_t must be a
    // non-zero power of two; use it directly instead of clamping to getMaxAlign
    // because aligned operator new only guarantees the requested alignment.
    std::optional<uint64_t> ExplicitAlign = Args[1].asInteger().tryZExtValue();
    if (!ExplicitAlign || !isPowerOf2_64(*ExplicitAlign)) {
      Executor.reportImmediateUB()
          << "Invalid alignment passed to aligned operator new.";
      return AnyValue::poison();
    }
    Alignment = *ExplicitAlign;
  }

  const IntrusiveRefCntPtr<MemoryObject> Obj = Ctx.allocate(
      AllocSize, Alignment, Name, AS, MemInitKind::Uninitialized, AllocKind);

  if (!Obj) {
    // std::nothrow overloads return a null pointer on allocation failure
    // instead of throwing std::bad_alloc.
    if (!NoThrow && (AllocKind == MemAllocKind::New ||
                     AllocKind == MemAllocKind::NewArray)) {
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
  // TODO: Also check for UB when the size (sized operator delete) or alignment
  // (aligned operator delete) mismatches the corresponding allocation.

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

  switch (classifyHeapLibFunc(LF)) {
  case HeapLibFuncKind::Malloc:
    return executeMalloc(Name, Type, Args, MemAllocKind::Malloc);
  case HeapLibFuncKind::Calloc:
    return executeCalloc(Name, Type, Args, MemAllocKind::Malloc);
  case HeapLibFuncKind::New:
    return executeMalloc(Name, Type, Args, MemAllocKind::New);
  case HeapLibFuncKind::NewNoThrow:
    return executeMalloc(Name, Type, Args, MemAllocKind::New,
                         /*NoThrow=*/true);
  case HeapLibFuncKind::NewAligned:
    return executeMalloc(Name, Type, Args, MemAllocKind::New,
                         /*NoThrow=*/false, /*HasExplicitAlign=*/true);
  case HeapLibFuncKind::NewAlignedNoThrow:
    return executeMalloc(Name, Type, Args, MemAllocKind::New,
                         /*NoThrow=*/true, /*HasExplicitAlign=*/true);
  case HeapLibFuncKind::NewArray:
    return executeMalloc(Name, Type, Args, MemAllocKind::NewArray);
  case HeapLibFuncKind::NewArrayNoThrow:
    return executeMalloc(Name, Type, Args, MemAllocKind::NewArray,
                         /*NoThrow=*/true);
  case HeapLibFuncKind::NewArrayAligned:
    return executeMalloc(Name, Type, Args, MemAllocKind::NewArray,
                         /*NoThrow=*/false, /*HasExplicitAlign=*/true);
  case HeapLibFuncKind::NewArrayAlignedNoThrow:
    return executeMalloc(Name, Type, Args, MemAllocKind::NewArray,
                         /*NoThrow=*/true, /*HasExplicitAlign=*/true);
  case HeapLibFuncKind::Free:
    return executeFree(Args,
                       FuncType->getParamType(0)->getPointerAddressSpace());
  case HeapLibFuncKind::None:
    break;
  }

  switch (LF) {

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
