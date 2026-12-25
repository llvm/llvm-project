//===-------- Tasking.cpp - NVPTX OpenMP tasks support ------------ C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Task implementation support.
//
// TODO: We should not allocate and execute the task in two steps. A new API is
//       needed for that though.
//
//===----------------------------------------------------------------------===//

#include "Allocator.h"
#include "DeviceTypes.h"
#include "DeviceUtils.h"
#include "Interface.h"
#include "State.h"

using namespace ompx;

namespace {

/// Runtime state for a task, kept in front of its descriptor.
///
/// Every task is executed immediately by the encountering thread. An untied
/// task re-enqueues itself at each task scheduling point: it stores the part
/// to resume at in its part id, passes its own descriptor to __kmpc_omp_task,
/// and returns. Running the task again from inside that call would nest one
/// level deeper for each scheduling point it reaches, and free the descriptor
/// while the outer execution still owns it. Instead, the call only records
/// that the task is to be resumed, and the execution that is already running
/// the task calls it again once it returns.
enum class TaskStateTy : uint8_t {
  /// The task is not being executed.
  Idle,
  /// The task is being executed.
  Running,
  /// The task re-enqueued itself while it was being executed.
  Resume
};

} // namespace

/// Keep the descriptor aligned as the allocator would have aligned it.
static constexpr uint64_t TaskStateSize = allocator::ALIGNMENT;
static_assert(sizeof(TaskStateTy) <= TaskStateSize,
              "task state does not fit in front of the descriptor");

static TaskStateTy *getTaskState(TaskDescriptorTy *TaskDescriptor) {
  return reinterpret_cast<TaskStateTy *>(
      utils::advancePtr(TaskDescriptor, -static_cast<int64_t>(TaskStateSize)));
}

/// Execute the task until it neither completes nor re-enqueues itself.
static void resumeTask(uint32_t TId, TaskDescriptorTy *TaskDescriptor) {
  TaskStateTy *TaskState = getTaskState(TaskDescriptor);
  while (*TaskState == TaskStateTy::Resume) {
    *TaskState = TaskStateTy::Running;
    TaskDescriptor->TaskFn(static_cast<int32_t>(TId), TaskDescriptor);
  }
}

static void freeTask(TaskDescriptorTy *TaskDescriptor) {
  memory::freeGlobal(getTaskState(TaskDescriptor), "explicit task descriptor");
}

extern "C" {

TaskDescriptorTy *__kmpc_omp_task_alloc(IdentTy *, int32_t, int32_t,
                                        size_t TaskSizeInclPrivateValues,
                                        size_t SharedValuesSize,
                                        TaskFnTy TaskFn) {
  auto TaskSizeInclPrivateValuesPadded =
      utils::alignUp(TaskSizeInclPrivateValues, sizeof(void *));
  auto TaskSizeTotal = TaskSizeInclPrivateValuesPadded + SharedValuesSize;
  auto *TaskState = reinterpret_cast<TaskStateTy *>(memory::allocGlobal(
      TaskStateSize + TaskSizeTotal, "explicit task descriptor"));
  *TaskState = TaskStateTy::Idle;
  TaskDescriptorTy *TaskDescriptor = reinterpret_cast<TaskDescriptorTy *>(
      utils::advancePtr(TaskState, TaskStateSize));
  TaskDescriptor->Payload =
      utils::advancePtr(TaskDescriptor, TaskSizeInclPrivateValuesPadded);
  TaskDescriptor->TaskFn = TaskFn;
  TaskDescriptor->PartId = 0;

  return TaskDescriptor;
}

int32_t __kmpc_omp_task(IdentTy *Loc, uint32_t TId,
                        TaskDescriptorTy *TaskDescriptor) {
  return __kmpc_omp_task_with_deps(Loc, TId, TaskDescriptor, 0, 0, 0, 0);
}

int32_t __kmpc_omp_task_with_deps(IdentTy *Loc, uint32_t TId,
                                  TaskDescriptorTy *TaskDescriptor, int32_t,
                                  void *, int32_t, void *) {
  TaskStateTy *TaskState = getTaskState(TaskDescriptor);

  // An untied task re-enqueued itself; the execution that is running it will
  // resume it.
  if (*TaskState != TaskStateTy::Idle) {
    *TaskState = TaskStateTy::Resume;
    return 0;
  }

  {
    state::DateEnvironmentRAII DERAII(Loc);
    *TaskState = TaskStateTy::Resume;
    resumeTask(TId, TaskDescriptor);
  }

  freeTask(TaskDescriptor);
  return 0;
}

void __kmpc_omp_task_begin_if0(IdentTy *Loc, uint32_t TId,
                               TaskDescriptorTy *TaskDescriptor) {
  state::enterDataEnvironment(Loc);
  // The compiler calls the task directly between this and
  // __kmpc_omp_task_complete_if0.
  TaskStateTy *TaskState = getTaskState(TaskDescriptor);
  *TaskState = TaskStateTy::Running;
}

void __kmpc_omp_task_complete_if0(IdentTy *Loc, uint32_t TId,
                                  TaskDescriptorTy *TaskDescriptor) {
  // Finish an untied task that re-enqueued itself.
  resumeTask(TId, TaskDescriptor);
  state::exitDataEnvironment();

  freeTask(TaskDescriptor);
}

void __kmpc_omp_wait_deps(IdentTy *Loc, uint32_t TId, int32_t, void *, int32_t,
                          void *) {}

void __kmpc_taskgroup(IdentTy *Loc, uint32_t TId) {}

void __kmpc_end_taskgroup(IdentTy *Loc, uint32_t TId) {}

int32_t __kmpc_omp_taskyield(IdentTy *Loc, uint32_t TId, int) { return 0; }

int32_t __kmpc_omp_taskwait(IdentTy *Loc, uint32_t TId) { return 0; }

void __kmpc_taskloop(IdentTy *Loc, uint32_t TId,
                     TaskDescriptorTy *TaskDescriptor, int,
                     uint64_t *LowerBound, uint64_t *UpperBound, int64_t, int,
                     int32_t, uint64_t, void *) {
  // Skip task entirely if empty iteration space.
  if (*LowerBound > *UpperBound)
    return;

  // The compiler has already stored lb and ub in the TaskDescriptorTy structure
  // as we are using a single task to execute the entire loop, we can leave
  // the initial task_t untouched
  __kmpc_omp_task_with_deps(Loc, TId, TaskDescriptor, 0, 0, 0, 0);
}

// Every task on the device is executed immediately by the encountering thread,
// and is complete once its structured block has finished. There is no
// completion event to register for a detachable task, so the event handle is
// null and fulfilling it (see omp_fulfill_event) does nothing.
void *__kmpc_task_allow_completion_event(IdentTy *Loc, uint32_t TId,
                                         TaskDescriptorTy *TaskDescriptor) {
  return nullptr;
}

int omp_in_final(void) {
  // treat all tasks as final... Specs may expect runtime to keep
  // track more precisely if a task was actively set by users... This
  // is not explicitly specified; will treat as if runtime can
  // actively decide to put a non-final task into a final one.
  return 1;
}

int omp_get_max_task_priority(void) { return 0; }

// Detachable tasks do not wait for their event on the device, see
// __kmpc_task_allow_completion_event.
void omp_fulfill_event(omp_event_handle_t Event) {}
}
