//===--- rtsan_mutex_priority.h - Realtime Sanitizer ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "sanitizer_common/sanitizer_internal_defs.h"

namespace __rtsan {

struct LockActionInfo {
  bool is_tracked{false};
  int requester_priority{-1};
  int owner_priority{-1};
  __sanitizer::ThreadID owner{};
};

void InitializeMutexPriority();
LockActionInfo BeforeLockAction(void *mutex);
void AfterLockAction(void *mutex, int result, const LockActionInfo &context);
void AfterMutexUnlock(void *mutex, int result);

} // namespace __rtsan
