//===--- Library.h - Library calls for llubi ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares common libcalls for llubi.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_UBAWAREINTERPRETER_LIBRARY_H
#define LLVM_LIB_UBAWAREINTERPRETER_LIBRARY_H

#include "llvm/UBAwareInterpreter/Context.h"
#include "llvm/UBAwareInterpreter/ExecutorBase.h"
#include "llvm/UBAwareInterpreter/Value.h"
#include <optional>
#include <string>

namespace llvm::ubi {

class Library {
  Context &Ctx;
  EventHandler &Handler;
  const DataLayout &DL;
  ExecutorBase &Executor;

  AnyValue executeAlloc(StringRef Name, Type *RetTy,
                        std::optional<uint64_t> AllocSize, uint64_t Alignment,
                        MemInitKind InitKind, bool NonNull);
  AnyValue executeMalloc(StringRef Name, Type *Type, ArrayRef<AnyValue> Args);
  AnyValue executeCalloc(StringRef Name, Type *Type, ArrayRef<AnyValue> Args);
  AnyValue executeFree(const AnyValue &PtrVal, unsigned AS);
  AnyValue executeMemTransfer(ArrayRef<AnyValue> Args, Intrinsic::ID IID);
  AnyValue executeMemset(ArrayRef<AnyValue> Args);
  AnyValue executePuts(ArrayRef<AnyValue> Args);
  AnyValue executePrintf(ArrayRef<AnyValue> Args);
  AnyValue executeExit(ArrayRef<AnyValue> Args);
  AnyValue executeAbort();
  AnyValue executeTerminate();

public:
  Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
          ExecutorBase &Executor);

  /// Simulates a call to an external allocator declaration annotated with
  /// LLVM allocator attributes (`allockind`, `allocsize`, `allocalign`,
  /// `allocptr`). Returns std::nullopt if the call does not carry a supported
  /// allocator attribute combination.
  std::optional<AnyValue> executeAllocatorCall(const CallBase &CB,
                                               ArrayRef<AnyValue> Args);

  /// Simulates a libcall. Returns std::nullopt if an unsupported LibFunc is
  /// passed. Note that the caller is responsible for ensuring the types and
  /// number of the arguments are correct.
  std::optional<AnyValue> executeLibcall(LibFunc LF, StringRef Name,
                                         FunctionType *FuncType,
                                         ArrayRef<AnyValue> Args);
};

} // namespace llvm::ubi

#endif // LLVM_LIB_UBAWAREINTERPRETER_LIBRARY_H
