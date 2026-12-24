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

  AnyValue executeMalloc(StringRef Name, Type *Type, ArrayRef<AnyValue> Args,
                         MemAllocKind AllocKind);
  AnyValue executeCalloc(StringRef Name, Type *Type, ArrayRef<AnyValue> Args,
                         MemAllocKind AllocKind);
  AnyValue executeFree(ArrayRef<AnyValue> Args, unsigned AS);
  AnyValue executeMemTransfer(ArrayRef<AnyValue> Args, Intrinsic::ID IID);
  AnyValue executeMemset(ArrayRef<AnyValue> Args);
  /// Execute POSIX bzero(s, n) via ExecutorBase::executeMemSet.
  AnyValue executeBzero(ArrayRef<AnyValue> Args);
  /// Execute C memcmp(s1, s2, n) via unified checked range reads.
  AnyValue executeMemcmp(ArrayRef<AnyValue> Args, Type *RetTy);
  /// Execute C strlen(s) via ExecutorBase::readCString.
  AnyValue executeStrlen(ArrayRef<AnyValue> Args, Type *RetTy);
  /// Execute C strcmp(s1, s2) / strncmp(s1, s2, n) via readCString.
  AnyValue executeStrcmp(ArrayRef<AnyValue> Args, Type *RetTy, bool Bounded);
  /// Execute C strcpy(dst, src) via readCString + checked range write.
  AnyValue executeStrcpy(ArrayRef<AnyValue> Args);
  /// Execute C strncpy(dst, src, n) via bounded readCString + checked write.
  AnyValue executeStrncpy(ArrayRef<AnyValue> Args);
  AnyValue executePuts(ArrayRef<AnyValue> Args);
  AnyValue executePrintf(ArrayRef<AnyValue> Args);
  AnyValue executeExit(ArrayRef<AnyValue> Args);
  AnyValue executeAbort();
  AnyValue executeTerminate();

public:
  Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
          ExecutorBase &Executor);

  /// Simulates a libcall. Returns std::nullopt if an unsupported LibFunc is
  /// passed. Note that the caller is responsible for ensuring the types and
  /// number of the arguments are correct.
  std::optional<AnyValue> executeLibcall(LibFunc LF, StringRef Name,
                                         FunctionType *FuncType,
                                         ArrayRef<AnyValue> Args);
};

} // namespace llvm::ubi

#endif // LLVM_LIB_UBAWAREINTERPRETER_LIBRARY_H
