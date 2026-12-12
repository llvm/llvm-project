//===- ExecutionContext.cpp - Debug Execution Context Support -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Debug/ExecutionContext.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Threading.h"

using namespace mlir;
using namespace mlir::tracing;

//===----------------------------------------------------------------------===//
// ActionActiveStack
//===----------------------------------------------------------------------===//

void ActionActiveStack::print(raw_ostream &os, bool withContext) const {
  os << "ActionActiveStack depth " << getDepth() << "\n";
  const ActionActiveStack *current = this;
  int count = 0;
  while (current) {
    llvm::errs() << llvm::formatv("#{0,3}: ", count++);
    current->action.print(llvm::errs());
    llvm::errs() << "\n";
    ArrayRef<IRUnit> context = current->action.getContextIRUnits();
    if (withContext && !context.empty()) {
      llvm::errs() << "Context:\n";
      llvm::interleave(
          current->action.getContextIRUnits(),
          [&](const IRUnit &unit) {
            llvm::errs() << "  - ";
            unit.print(llvm::errs());
          },
          [&]() { llvm::errs() << "\n"; });
      llvm::errs() << "\n";
    }
    current = current->parent;
  }
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
void ActionActiveStack::dump() const {
  print(llvm::errs(), /*withContext=*/true);
  llvm::errs() << "\n";
}
#endif

//===----------------------------------------------------------------------===//
// ExecutionContext
//===----------------------------------------------------------------------===//

void ExecutionContext::registerObserver(Observer *observer) {
  observers.push_back(observer);
}

void ExecutionContext::operator()(llvm::function_ref<void()> transform,
                                  const Action &action) {
  ProcessingState *state = nullptr;
  {
    std::lock_guard<std::mutex> lock(threadStatesMutex);
    // Note: operator[] may cause the map to grow. The references/pointers to
    // other objects (already used in other threads) are assumed to remain valid
    // in this case due to std::unordered_map behavior.
    state = &threadStates[llvm::get_threadid()];
  }

  // Update the top of the stack with the current action.
  int depth = 0;
  if (state->actionStack)
    depth = state->actionStack->getDepth() + 1;
  ActionActiveStack info{state->actionStack, action, depth};
  state->actionStack = &info;
  llvm::scope_exit raii([&]() {
    state->actionStack = info.getParent();
    // current action stack is exhausted, reset the state to initial values:
    if (state->actionStack == nullptr) {
      state->depthToBreak = std::nullopt;
      state->rerunControlStack.clear();
    }
  });
  Breakpoint *breakpoint = nullptr;

  // Invoke the callback here and handles control requests here.
  auto handleUserInput = [&]() -> bool {
    if (!onBreakpointControlExecutionCallback)
      return true;
    auto todoNext = onBreakpointControlExecutionCallback(state->actionStack);
    switch (todoNext) {
    case ExecutionContext::Apply:
      state->depthToBreak = std::nullopt;
      return true;
    case ExecutionContext::Skip:
      state->depthToBreak = std::nullopt;
      return false;
    case ExecutionContext::Step:
      state->depthToBreak = depth + 1;
      return true;
    case ExecutionContext::Next:
      state->depthToBreak = depth;
      return true;
    case ExecutionContext::Finish:
      state->depthToBreak = depth - 1;
      return true;
    case ExecutionContext::Rerun:
      state->depthToBreak = std::nullopt;
      state->rerunControlStack.push_back(depth);
      return true;
    }
    llvm::report_fatal_error("Unknown control request");
  };

  auto rerunCurrentActionIfRequested = [&]() -> bool {
    if (!state->rerunControlStack.empty() &&
        state->rerunControlStack.back() == depth) {
      // If the user requested to rerun this action, we do it here.
      state->rerunControlStack.pop_back();
      state->actionStack = info.getParent();
      (*this)(transform, action);
      return true;
    }
    return false;
  };

  // Try to find a breakpoint that would hit on this action.
  // Right now there is no way to collect them all, we stop at the first one.
  for (auto *breakpointManager : breakpoints) {
    breakpoint = breakpointManager->match(action);
    if (breakpoint)
      break;
  }
  info.setBreakpoint(breakpoint);

  bool shouldExecuteAction = true;
  // If we have a breakpoint, or if `depthToBreak` was previously set and the
  // current depth matches, we invoke the user-provided callback.
  if (breakpoint || (state->depthToBreak && depth <= state->depthToBreak))
    shouldExecuteAction = handleUserInput();

  // Notify the observers about the current action.
  for (auto *observer : observers)
    observer->beforeExecute(state->actionStack, breakpoint,
                            shouldExecuteAction);

  if (shouldExecuteAction) {
    // Execute the action here.
    transform();

    // Notify the observers about completion of the action.
    for (auto *observer : observers)
      observer->afterExecute(state->actionStack);
  }

  if (rerunCurrentActionIfRequested())
    return;

  if (state->depthToBreak && depth <= state->depthToBreak) {
    handleUserInput();
    rerunCurrentActionIfRequested();
  }
}
