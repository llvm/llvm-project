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

/// Extended library functions modeled by llubi outside TargetLibraryInfo's
/// LibFunc enum.
///
/// This enum collects external library and runtime functions that are not
/// included in TargetLibraryInfo.td (LibFunc), yet are essential and must be
/// modeled by llubi (such as POSIX threading/synchronization, C11 threads,
/// GNU extensions, and Itanium C++ ABI guards). Because TargetLibraryInfo
/// intentionally excludes these functions and keeps its FuncArgTypeID signature
/// table private to TargetLibraryInfo.cpp, ExLibFunc provides an extensible
/// counterpart inside llubi driven by ExLibFuncs.def as a single source of
/// truth without writing per-function signature predicates.
enum class ExLibFunc : unsigned {
  /// Not a recognized extended library function.
  NotExLibFunc = 0,
#define EXLIB_FUNC(ENUM, NAME, RET, ...) ENUM,
#include "ExLibFuncs.def"
};

/// Built-in library call dispatcher for llubi, handling both TargetLibraryInfo
/// LibFuncs (heap alloc/free, memory ops, stdio, process exit) and extended
/// library primitives (ExLibFunc) outside TargetLibraryInfo.td.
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
  AnyValue executePuts(ArrayRef<AnyValue> Args);
  AnyValue executePrintf(ArrayRef<AnyValue> Args);
  AnyValue executeExit(ArrayRef<AnyValue> Args);
  AnyValue executeAbort();
  AnyValue executeTerminate();

  /// Return the IR instruction currently being executed (for error reporting).
  const Instruction &getCurrentInst() const {
    assert(Executor.CurrentFrame && Executor.CurrentFrame->BB &&
           "Expected an active frame and basic block.");
    return *Executor.CurrentFrame->PC;
  }

  /// Look up \p Callee in the extended libcall table and validate its
  /// prototype, mirroring TargetLibraryInfo::getLibFunc(). Returns
  /// ExLibFunc::NotExLibFunc silently for unrecognized symbols, or reports a
  /// prototype error and returns ExLibFunc::NotExLibFunc on mismatch.
  ExLibFunc getExLibFunc(const Function &Callee);
  /// Dispatch a validated ExLibFunc call.
  std::optional<AnyValue> executeExLibcall(ExLibFunc EF,
                                           ArrayRef<AnyValue> Args);
  /// Dispatch TargetLibraryInfo libcalls (heap and libc/C++). Returns
  /// std::nullopt if \p LF is not implemented by Library.
  std::optional<AnyValue> executeTLILibcall(LibFunc LF, StringRef Name,
                                            FunctionType *FuncType,
                                            ArrayRef<AnyValue> Args);

public:
  Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
          ExecutorBase &Executor);

  /// Resolve and simulate a built-in library call, covering both
  /// TargetLibraryInfo LibFuncs (queried via the active frame's TLI) and
  /// modeled ExLibFuncs.
  ///
  /// \p Name is the call-site instruction name used to label allocated heap
  /// objects. Performs recognition, prototype validation, and unified
  /// poison-argument checking before dispatching. Returns std::nullopt if
  /// \p Callee is not a handled built-in.
  std::optional<AnyValue> executeLibcall(const Function &Callee, StringRef Name,
                                         ArrayRef<AnyValue> Args);
};

} // namespace llvm::ubi

#endif // LLVM_LIB_UBAWAREINTERPRETER_LIBRARY_H
