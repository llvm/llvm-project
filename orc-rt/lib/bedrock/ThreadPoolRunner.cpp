//===- ThreadPoolRunner.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Contains the implementation of APIs in the orc-rt/bedrock/ThreadPoolRunner.h
// header.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/ThreadPoolRunner.h"

#include <algorithm>
#include <cassert>

namespace orc_rt {

ThreadPoolRunner::ThreadPoolRunner(size_t NumThreads) {
  Workers.reserve(NumThreads);
  for (size_t I = 0; I < NumThreads; ++I)
    Workers.emplace_back([this]() { workerLoop(); });
}

ThreadPoolRunner::~ThreadPoolRunner() {
  // A joinable worker means shutdown() was never called (or has not finished).
  assert(std::none_of(Workers.begin(), Workers.end(),
                      [](const std::thread &W) { return W.joinable(); }) &&
         "ThreadPoolRunner destroyed without shutdown");
}

void ThreadPoolRunner::dispatch(Task T) {
  {
    std::scoped_lock<std::mutex> Lock(M);
    if (Stop)
      return;
    Pending.push_back(std::move(T));
  }
  CV.notify_one();
}

void ThreadPoolRunner::shutdown() {
  {
    std::scoped_lock<std::mutex> Lock(M);
    if (Stop)
      return;
    Stop = true;
  }
  CV.notify_all();
  for (auto &Worker : Workers) {
    assert(Worker.get_id() != std::this_thread::get_id() &&
           "ThreadPoolRunner::shutdown called from a worker thread");
    Worker.join();
  }
}

void ThreadPoolRunner::workerLoop() {
  while (true) {
    Task T;
    {
      std::unique_lock<std::mutex> Lock(M);
      CV.wait(Lock, [this]() { return !Pending.empty() || Stop; });

      if (Pending.empty() && Stop)
        return;

      T = std::move(Pending.back());
      Pending.pop_back();
    }

    T();
  }
}

} // namespace orc_rt
