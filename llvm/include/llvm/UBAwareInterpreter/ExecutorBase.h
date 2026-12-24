//===--- ExecutorBase.h - Non-visitor methods of InstExecutor -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares non-visitor methods of InstExecutor for code reuse.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_UBAWAREINTERPRETER_EXECUTORBASE_H
#define LLVM_UBAWAREINTERPRETER_EXECUTORBASE_H

#include "llvm/IR/Intrinsics.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/UBAwareInterpreter/Context.h"
#include "llvm/UBAwareInterpreter/Value.h"
#include <optional>
#include <string>
#include <utility>

namespace llvm::ubi {

enum class FrameState {
  // It is about to enter the function.
  // Valid transition:
  //   -> Running
  Entry,
  // It is executing instructions inside the function.
  // Valid transitions:
  //   -> Pending (on call)
  //   -> Exit (on return)
  Running,
  // It is about to enter a callee or handle return value from the callee.
  // Valid transitions:
  //   -> Running (after returning from callee)
  Pending,
  // It is about to return the control to the caller.
  Exit,
};

/// Context for a function call.
/// This struct maintains the state during the execution of a function,
/// including the control flow, values of executed instructions, and stack
/// objects.
struct Frame {
  Function &Func;
  Frame *LastFrame;
  CallBase *CallSite;
  ArrayRef<AnyValue> Args;
  AnyValue &RetVal;

  TargetLibraryInfo TLI;
  BasicBlock *BB;
  BasicBlock::iterator PC;
  FrameState State = FrameState::Entry;
  // Stack objects allocated in this frame. They will be automatically freed
  // when the function returns.
  SmallVector<IntrusiveRefCntPtr<MemoryObject>> Allocas;
  // Values of arguments and executed instructions in this function.
  DenseMap<Value *, AnyValue> ValueMap;

  // Reserved for in-flight subroutines.
  Function *ResolvedCallee = nullptr;
  SmallVector<AnyValue> CalleeArgs;
  // Temporary memory objects created via pointer arguments with byval.
  // They belong to the caller.
  SmallVector<IntrusiveRefCntPtr<MemoryObject>> CalleeByValArgs;
  AnyValue CalleeRetVal;
  bool HasInaccessibleStackObjects = false;

  LLVM_ABI Frame(Function &F, CallBase *CallSite, Frame *LastFrame,
                 ArrayRef<AnyValue> Args, AnyValue &RetVal,
                 const TargetLibraryInfoImpl &TLIImpl);
};

enum class DiagnosticKind {
  ImmediateUB,
  Error,
};

class DiagnosticReporter;

/// Base class of the instruction executor. It provides the interface shared by
/// the interpreter, the built-in libfunc handling, and EventHandler callbacks.
class ExecutorBase {
  friend class DiagnosticReporter;

protected:
  Context &Ctx;
  EventHandler &Handler;
  Frame *CurrentFrame = nullptr;
  std::optional<ProgramExitInfo> ExitInfo;

  ExecutorBase(Context &C, EventHandler &H)
      : Ctx(C), Handler(H), ExitInfo(std::nullopt) {}
  ~ExecutorBase() = default;

private:
  LLVM_ABI void reportImmediateUBString(StringRef Msg);
  LLVM_ABI void reportErrorString(StringRef Msg);

public:
  LLVM_ABI DiagnosticReporter reportImmediateUB();
  LLVM_ABI DiagnosticReporter reportError();

  /// Check if the upcoming memory access is valid. Returns the resolved memory
  /// object and offset if it is valid.
  LLVM_ABI std::pair<MemoryObject *, uint64_t>
  verifyMemAccess(const Pointer &Ptr, uint64_t AccessSize, Align Alignment,
                  bool IsStore);

  LLVM_ABI AnyValue load(const AnyValue &Ptr, Align Alignment, Type *ValTy,
                         bool NoUndef);
  LLVM_ABI void store(const AnyValue &Ptr, Align Alignment, const AnyValue &Val,
                      Type *ValTy);

  /// Copy `Length` bytes from `Src` to `Dest` according to the intrinsic `IID`.
  /// If `IsLibCall` is true, the C library semantics are used instead.
  LLVM_ABI void executeMemTransfer(const AnyValue &Dest, const AnyValue &Src,
                                   const AnyValue &Length, Intrinsic::ID IID,
                                   bool IsLibCall);

  /// Fill `Length` bytes at `Dest` with `Val`.
  LLVM_ABI void executeMemSet(const AnyValue &Dest, const AnyValue &Val,
                              const AnyValue &Length);

  /// Read a NUL-terminated C string from guest memory (optionally capped at
  /// \p MaxLen bytes). Returns std::nullopt if the memory access is invalid or
  /// the string contains uninitialized/poison bytes.
  LLVM_ABI std::optional<std::string>
  readCString(const Pointer &Ptr,
              std::optional<uint64_t> MaxLen = std::nullopt);

  /// Verify that every byte in `[Offset, Offset + Len)` of \p MO is concrete
  /// (not uninitialized or poison), reporting immediate UB on failure.
  LLVM_ABI bool verifyConcreteRead(const MemoryObject &MO, uint64_t Offset,
                                   uint64_t Len);

  Context &getContext() const { return Ctx; }

  LLVM_ABI void requestProgramExit(ProgramExitInfo::ProgramExitKind Kind,
                                   uint64_t ExitCode = 0);
  LLVM_ABI void setFailed();

  LLVM_ABI bool hasProgramExited() const;
  LLVM_ABI std::optional<ProgramExitInfo> getExitInfo() const;

  LLVM_ABI unsigned getIntSize() const;

  LLVM_ABI void dumpStackTrace() const;
};

class DiagnosticReporter {
  ExecutorBase &Executor;
  std::string Buf;
  raw_string_ostream OS;
  AnyValuePrinter Printer;
  DiagnosticKind Kind;

public:
  DiagnosticReporter(ExecutorBase &E, DiagnosticKind K)
      : Executor(E), OS(Buf), Printer(E.Ctx, OS), Kind(K) {}

  DiagnosticReporter(const DiagnosticReporter &) = delete;
  DiagnosticReporter(DiagnosticReporter &&) noexcept = delete;

  DiagnosticReporter &operator=(const DiagnosticReporter &) = delete;
  DiagnosticReporter &operator=(DiagnosticReporter &&) noexcept = delete;

  ~DiagnosticReporter() {
    switch (Kind) {
    case DiagnosticKind::ImmediateUB:
      Executor.reportImmediateUBString(Buf);
      break;
    case DiagnosticKind::Error:
      Executor.reportErrorString(Buf);
      break;
    }
  }

  template <typename T> DiagnosticReporter &operator<<(const T &Val) {
    Printer << Val;
    return *this;
  }
};

} // namespace llvm::ubi

#endif // LLVM_UBAWAREINTERPRETER_EXECUTORBASE_H
