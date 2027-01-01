//===- CallAsyncAndBlockCurrentThread.h - Blocking call ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// callAsyncAndBlockCurrentThread: call an async function and block the
// calling thread until its result is available.
//
// This lives in its own header so that uses are deliberate and easy to spot in
// review: see the WARNING below.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_CALLASYNCANDBLOCKCURRENTTHREAD_H
#define ORC_RT_BEDROCK_CALLASYNCANDBLOCKCURRENTTHREAD_H

#include "orc-rt/bedrock/Session.h"
#include "orc-rt/bedrock/TaskDispatcher.h"
#include "orc-rt/support/CallableTraitsHelper.h"

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace orc_rt {

/// Equivalent to callAsyncAndBlockCurrentThread(Session &, Op, Args...) (see
/// below), but uses D directly. Intended for dispatchers used without a
/// Session (e.g. in tests). All calls must have returned before D's shutdown
/// method is called.
template <typename OpFn, typename... ArgTs>
auto callAsyncAndBlockCurrentThread(TaskDispatcher &D, OpFn &&Op,
                                    ArgTs &&...Args) noexcept {
  using OpArgsTuple = typename CallableArgInfo<OpFn>::args_tuple_type;
  static_assert(std::tuple_size_v<OpArgsTuple> >= 1,
                "Op does not take any arguments (cannot be an async function)");
  static_assert(std::is_void_v<typename CallableArgInfo<OpFn>::return_type>,
                "Op's return type is not void (cannot be an async function)");
  using ReturnFn = std::tuple_element_t<0, OpArgsTuple>;
  using ReturnFnArgsTuple = typename CallableArgInfo<ReturnFn>::args_tuple_type;
  static_assert(std::tuple_size_v<ReturnFnArgsTuple> == 1,
                "First argument is not a return function "
                "(i.e. a callable with one argument)");
  using ReturnArgT = std::tuple_element_t<0, ReturnFnArgsTuple>;
  using ResultT = std::decay_t<ReturnArgT>;

  // One-shot, thread-safe "ready" flag that can be waited on or polled. Shared
  // by this function (which waits on it), the ReturnFunction below (which sets
  // it), and the Ready predicate passed to ensureProgressUntil (which polls
  // it).
  struct ReadyState {
    std::mutex M;
    std::condition_variable CV;
    std::atomic<bool> Ready{false};
  };

  // Return function callback. Sets the value and then raises and notifies the
  // ready flag.
  class ReturnFunction {
  public:
    ReturnFunction(std::shared_ptr<ReadyState> RS,
                   std::optional<ResultT> &Result) noexcept
        : RS(std::move(RS)), Result(Result) {}
    ReturnFunction(ReturnFunction &&) noexcept = default;
    ~ReturnFunction() {
      // Contract violation: the caller would block forever. Fail loudly, in
      // release builds too.
      if (RS) {
        assert(false && "return function destroyed without being called");
        abort();
      }
    }

    void operator()(ReturnArgT R) noexcept {
      // Contract violation: the caller may already have returned, so Result
      // may be dangling. Fail loudly, in release builds too, before touching
      // it.
      if (!RS) {
        assert(false && "return function called more than once");
        abort();
      }
      Result.emplace(std::forward<ReturnArgT>(R));
      // Take ownership of RS to avoid the following:
      // 1. This ReturnFunction is captured into a context that will be
      //    destroyed when callAsyncAndBlockCurrentThread returns, and
      // 2. The captured ReturnFunction is invoked from another thread.
      // In that case the ReturnFunction would be destroyed after Ready is set,
      // and before CV is notified, leading to a use-after-free. Taking
      // ownership of RS locally avoids this.
      auto TmpRS = std::move(RS);
      {
        std::scoped_lock<std::mutex> Lock(TmpRS->M);
        TmpRS->Ready.store(true, std::memory_order_release);
      }
      TmpRS->CV.notify_all();
    }

  private:
    std::shared_ptr<ReadyState> RS;
    std::optional<ResultT> &Result;
  };

  // Shared ready flag and function result.
  auto RS = std::make_shared<ReadyState>();
  std::optional<ResultT> Result;

  // Call the async op directly.
  Op(ReturnFunction(RS, Result), std::forward<ArgTs>(Args)...);

  // Early out if the result is already ready (e.g. Op called its return
  // function inline, or the result was delivered from another thread before Op
  // returned). This is an optimization, not part of the contract: callers
  // should not rely on it to avoid running tasks on the calling thread.
  if (RS->Ready.load(std::memory_order_acquire)) {
    assert(Result.has_value() && "Ready, but no value set");
    return std::move(*Result);
  }

  // No result yet. Tell the TaskDispatcher to ensure progress until the result
  // is ready.
  D.ensureProgressUntil(
      [RS]() noexcept { return RS->Ready.load(std::memory_order_acquire); });

  // Wait for result.
  {
    std::unique_lock<std::mutex> Lock(RS->M);
    RS->CV.wait(Lock, [&]() noexcept {
      return RS->Ready.load(std::memory_order_relaxed);
    });
  }

  assert(Result.has_value() && "Ready returned, but no value set");
  return std::move(*Result);
}

/// Call Op on the calling thread, then block until the result that Op
/// produces asynchronously is available, and return it.
///
/// WARNING: Prefer async calls. Use this only when the result must be
///          processed on the calling thread, e.g. when a synchronous API
///          (such as a dlopen implemented via DlfcnLoaderAdapter) must make
///          async calls to service a request.
///
/// Op's first parameter is its return function, and Args are passed after it.
/// Op is called immediately, with a return function compatible with that
/// parameter's type. Op should start the operation and return; the result is
/// delivered by calling the return function, either before Op returns or later,
/// from any thread. The result type comes from Op's signature: it is the
/// decayed parameter type of Op's return function. The return function must be
/// called exactly once: calling it twice, or destroying it without calling it,
/// is a contract violation and aborts the process (in all builds). Ops that can
/// fail should use a fallible result type (e.g. Error or Expected<T>) and pass
/// an error describing the failure.
///
/// While the calling thread is blocked, S's TaskDispatcher keeps dispatched
/// tasks moving. Depending on the dispatcher, that may mean running other
/// tasks on the calling thread.
///
/// DEADLOCK HAZARD: Because the result is awaited on the calling thread, any
/// locks held by the caller remain held while it waits. So once Op has
/// returned, work still needed to produce the result must not need those locks
/// on another thread, and tasks that S's dispatcher runs on the calling thread
/// while it waits must be safe to run with those locks held.
///
/// All calls must have returned before S is destroyed, since S's destructor
/// shuts down its dispatcher.
template <typename OpFn, typename... ArgTs>
auto callAsyncAndBlockCurrentThread(Session &S, OpFn &&Op,
                                    ArgTs &&...Args) noexcept {
  return callAsyncAndBlockCurrentThread(*S.Dispatcher, std::forward<OpFn>(Op),
                                        std::forward<ArgTs>(Args)...);
}

} // namespace orc_rt

#endif // ORC_RT_BEDROCK_CALLASYNCANDBLOCKCURRENTTHREAD_H
