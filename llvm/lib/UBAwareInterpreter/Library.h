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

/// Internal interface allowing Library to invoke InstExecutor's cooperative
/// thread scheduler without exposing scheduler state in public ExecutorBase.h.
/// Methods that may suspend the calling thread return std::optional<AnyValue>:
/// an engaged value indicates synchronous completion, while std::nullopt
/// indicates the call suspended (leaving FrameState::Pending) or terminated
/// execution.
class ThreadRuntime {
public:
  virtual ~ThreadRuntime() = default;

  /// Spawn a cooperative child thread starting at \p StartFn with \p Arg,
  /// applying StartFn's entry parameter contracts and writing the new thread
  /// handle to \p HandlePtr before publishing the thread.
  /// Returns false if an error or immediate UB occurred.
  virtual bool spawnThread(const AnyValue &HandlePtr, Function &StartFn,
                           AnyValue Arg) = 0;

  /// Join logical thread \p TargetHandle on behalf of the current thread.
  /// Returns 0 if already exited, or std::nullopt after suspending the caller
  /// in FrameState::Pending or reporting an error.
  virtual std::optional<AnyValue> joinThread(uint64_t TargetHandle) = 0;
};

/// Built-in library call dispatcher for llubi, handling both TargetLibraryInfo
/// LibFuncs (heap alloc/free, memory ops, stdio, process exit) and extended
/// library primitives (ExLibFunc: POSIX threading/sync, C11 threads, GNU
/// extensions, and Itanium C++ ABI guards).
class Library {
  Context &Ctx;
  EventHandler &Handler;
  const DataLayout &DL;
  ExecutorBase &Executor;
  ThreadRuntime &Threads;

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
  /// Validate pthread_create arguments and spawn a cooperative child thread.
  /// Always completes synchronously (returning 0 on success).
  AnyValue executePthreadCreate(ArrayRef<AnyValue> Args);
  /// Validate pthread_join arguments and join or block on the target thread.
  std::optional<AnyValue> executePthreadJoin(ArrayRef<AnyValue> Args);
  /// Dispatch a validated ExLibFunc call. Returns an engaged AnyValue on
  /// synchronous completion, or std::nullopt if the call suspended or exited.
  std::optional<AnyValue> executeExLibcall(ExLibFunc EF,
                                           ArrayRef<AnyValue> Args);
  /// Dispatch TargetLibraryInfo libcalls (heap and libc/C++). Returns
  /// std::nullopt if \p LF is not implemented by Library.
  std::optional<AnyValue> executeTLILibcall(LibFunc LF, StringRef Name,
                                            FunctionType *FuncType,
                                            ArrayRef<AnyValue> Args);

public:
  Library(Context &Ctx, EventHandler &Handler, const DataLayout &DL,
          ExecutorBase &Executor, ThreadRuntime &Threads);

  /// Resolve and simulate a built-in library call, covering both
  /// TargetLibraryInfo LibFuncs (queried via the active frame's TLI) and
  /// extended library primitives (ExLibFunc).
  ///
  /// \p Name is the call-site instruction name used to label allocated heap
  /// objects. Performs recognition, prototype validation, and unified
  /// poison-argument checking before dispatching. Returns true if \p Callee
  /// was handled (or if validation exited the program), populating \p Result
  /// only on synchronous completion and leaving it std::nullopt on suspension
  /// or program exit; returns false if \p Callee is not a handled built-in.
  bool executeLibcall(const Function &Callee, StringRef Name,
                      ArrayRef<AnyValue> Args, std::optional<AnyValue> &Result);
};

} // namespace llvm::ubi

#endif // LLVM_LIB_UBAWAREINTERPRETER_LIBRARY_H
