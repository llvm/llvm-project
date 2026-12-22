//===----------- TaskDispatcher.h - Task dispatch utils ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Task type and TaskDispatcher class.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_TASKDISPATCHER_H
#define ORC_RT_BEDROCK_TASKDISPATCHER_H

#include "orc-rt/support/move_only_function.h"

namespace orc_rt {

/// A unit of work to be run by a TaskDispatcher.
using Task = move_only_function<void()>;

/// Abstract base for classes that dispatch Tasks.
class TaskDispatcher {
public:
  virtual ~TaskDispatcher();

  /// Run the given task.
  virtual void dispatch(Task T) = 0;

  /// Called by Session. Should cause further dispatches to be rejected, and
  /// wait until all previously dispatched tasks have completed.
  ///
  /// Session calls this from its destructor, after the Session has finished
  /// shutting down, so implementations may block (e.g. joining worker
  /// threads). Session never calls it from a task that this dispatcher is
  /// running (so long as the Session itself is not destroyed from such a
  /// task).
  ///
  /// Session always calls shutdown before destroying its dispatcher, so
  /// implementations may require (and assert) that shutdown has been called
  /// before destruction.
  virtual void shutdown() = 0;
};

} // End namespace orc_rt

#endif // ORC_RT_BEDROCK_TASKDISPATCHER_H
