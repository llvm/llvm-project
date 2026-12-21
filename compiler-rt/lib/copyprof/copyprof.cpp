//===-- copyprof.cpp ------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// This file implements the core CopyProf runtime initialization and callback
/// functions inserted by the instrumentation passes.
///
//===----------------------------------------------------------------------===//

#include "copyprof_allocator.h"
#include "copyprof_file_backend.h"
#include "copyprof_flags.h"
#include "copyprof_interceptors.h"
#include "copyprof_interface_internal.h"
#include "copyprof_per_object_state.h"
#include "copyprof_report_backend.h"
#include "copyprof_report_sink.h"
#include "copyprof_reporting.h"
#include "copyprof_shadow.h"
#include "copyprof_state.h"
#include "copyprof_stderr_backend.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_internal_defs.h"

using namespace __copyprof;

namespace __copyprof {

// Whether CopyProf has been initialized.
bool copyprof_is_initialized;
// Whether CopyProf is currently initializing.
bool copyprof_init_is_running;

static void CheckUnwind() {
  UNINITIALIZED BufferedStackTrace trace;
  trace.Unwind(StackTrace::GetCurrentPc(), GET_CURRENT_FRAME(),
               /*context=*/nullptr, common_flags()->fast_unwind_on_check);
  trace.Print();
}

static ReportBackend* CreateReportBackend() {
  const char* path = flags()->report_output_file;
  if (path == nullptr || path[0] == '\0')
    return StderrBackend::Create();
  ReportBackend* backend = FileBackend::Create(path);
  if (backend == nullptr)
    Die();
  return backend;
}

static void Initialize() {
  if (LIKELY(copyprof_is_initialized))
    return;
  SanitizerToolName = "CopyProf";
  CHECK(!copyprof_init_is_running &&
        "BUG: CopyProf Initialize() must not call itself.");
  copyprof_init_is_running = true;
  CacheBinaryName();
  InitializeFlags();
  // CopyProf uses interception so ensure we're not statically linked.
  __interception::DoesNotSupportStaticLinking();
  SetCheckUnwindCallback(&CheckUnwind);
  InitializePlatformEarly();
  InitializeInterceptors();
  InitializeShadowMemory();
  InitializePerObjectTracking();
  InitializeCopyProfAllocator();
  EnableBackgroundFlushing(CreateReportBackend());
  // Threads generally return their report buffers to the sink when they exit or
  // when their buffers are full. If they keep running past `atexit` handlers,
  // those reports will be lost.
  // Whichever thread invokes `exit()` (typically the main thread) executes the
  // `atexit` handlers without running its thread-local destructors first, so
  // return its buffer explicitly before disabling background flushing.
  Atexit([]() {
    ReturnCurrentThreadReportBuffer();
    DisableBackgroundFlushing();
  });
  copyprof_init_is_running = false;
  copyprof_is_initialized = true;
}

static void MaybeUpdateSmfContext(SmfContext context) {
  // Only entering a top level special member function changes the current
  // context. The context logically remains the same until control flow leaves
  // the top level function.
  if (__copyprof_state.construct_nesting_level == 0 &&
      __copyprof_state.copy_nesting_level == 0 &&
      __copyprof_state.destruct_nesting_level == 0) {
    __copyprof_state.smf_context = context;
  }
}

// Updates shadow memory for `[addr, addr + size)` according to the current SMF
// context: no update in `DTOR` context (objects may mutate their memory during
// destruction, but that must not invalidate its classification as an
// unnecessary copy), marked as copy in `COPY` context, and marked as non-copy
// otherwise.
static void UpdateShadow(const void* addr, uptr size) {
  if (UNLIKELY(__copyprof_state.smf_context == SmfContext::DTOR))
    return;
  MarkApplicationMemory(addr, size,
                        __copyprof_state.smf_context == SmfContext::COPY);
}

// Marks the shadow memory of an object that is being constructed. Unlike for
// stores, this also happens in `DTOR` context (see `SmfContext`).
static void MarkConstructedObject(const void* this_ptr, uptr obj_size) {
  MarkApplicationMemory(
      this_ptr, obj_size,
      ShouldMarkNewMemoryAsCopy(__copyprof_state.smf_context));
}

static void CopyMemberFunctionEnter(const void* this_ptr, uptr obj_size) {
  MaybeUpdateSmfContext(SmfContext::COPY);
  // Currently, only top-level copies are reported, so only top-level objects
  // get per-object state which is then removed when the corresponding top-level
  // d'tor exits. A nested object copy is not individually marked as a copy and
  // is typically destroyed by a nested d'tor, so its state would never be
  // removed (from the object state map).
  if (__copyprof_state.copy_nesting_level++ == 0 &&
      __copyprof_state.smf_context == SmfContext::COPY) {
    InitPerObjectState(this_ptr, obj_size);
    __copyprof_state.current_this_ptr = this_ptr;
  }
}

static void CopyMemberFunctionExit(const void* this_ptr, uptr obj_size) {
  --__copyprof_state.copy_nesting_level;
  MaybeUpdateSmfContext(SmfContext::NONE);
}

}  // namespace __copyprof

void __copyprof_init_once() { Initialize(); }

void __copyprof_ctor_enter_callback(const void* this_ptr, uptr obj_size) {
  MaybeUpdateSmfContext(SmfContext::CTOR);
  ++__copyprof_state.construct_nesting_level;
  MarkConstructedObject(this_ptr, obj_size);
}

void __copyprof_ctor_exit_callback(const void* this_ptr, uptr obj_size) {
  --__copyprof_state.construct_nesting_level;
  MaybeUpdateSmfContext(SmfContext::NONE);
}

void __copyprof_copy_ctor_enter_callback(const void* this_ptr,
                                         const void* other_ptr, uptr obj_size) {
  CopyMemberFunctionEnter(this_ptr, obj_size);
  MarkConstructedObject(this_ptr, obj_size);
}

void __copyprof_copy_ctor_exit_callback(const void* this_ptr,
                                        const void* other_ptr, uptr obj_size) {
  CopyMemberFunctionExit(this_ptr, obj_size);
}

void __copyprof_copy_assign_op_enter_callback(const void* this_ptr,
                                              const void* other_ptr,
                                              uptr obj_size) {
  CopyMemberFunctionEnter(this_ptr, obj_size);
  // Unlike a c'tor, a copy assignment overwrites an existing object, so it is
  // treated like a store.
  UpdateShadow(this_ptr, obj_size);
}

void __copyprof_copy_assign_op_exit_callback(const void* this_ptr,
                                             const void* other_ptr,
                                             uptr obj_size) {
  CopyMemberFunctionExit(this_ptr, obj_size);
}

void __copyprof_dtor_enter_callback(const void* this_ptr, uptr obj_size) {
  MaybeUpdateSmfContext(SmfContext::DTOR);
  if (__copyprof_state.destruct_nesting_level++ == 0) {
    // Control flow just entered the top-level d'tor. Optimistically mark
    // `is_transitive_copy` as `true`. If any subsequent d'tor observes object
    // memory marked as not copy, then the flag will be set to `false`.
    __copyprof_state.is_transitive_copy = true;
  }
}

void __copyprof_dtor_exit_callback(const void* this_ptr, uptr obj_size) {
  --__copyprof_state.destruct_nesting_level;
  MaybeUpdateSmfContext(SmfContext::NONE);
  // If this is the top level-dtor and `this` is transitively marked as copy,
  // then an object has been found whose transitively owned memory is marked as
  // copy, so a report is logged.
  __copyprof_state.is_transitive_copy &= IsMarkedAsCopy(this_ptr, obj_size);
  if (__copyprof_state.destruct_nesting_level == 0 &&
      __copyprof_state.is_transitive_copy) {
    LogCopyProfReport(GET_CALLER_PC(), GET_CURRENT_FRAME(),
                      GetPerObjectTrackedSize(this_ptr),
                      GetPerObjectDidAllocate(this_ptr));
  }
  // Clean up per-object state when top-level destructor exits.
  if (__copyprof_state.destruct_nesting_level == 0) {
    RemovePerObjectState(this_ptr);
  }
}

void __copyprof_store_callback(const void* addr, uptr size) {
  UpdateShadow(addr, size);
}
