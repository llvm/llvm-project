//===-- tsan_interceptors_libdispatch.h -------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of ThreadSanitizer (TSan), a race detector.
//
// Callback wrapping shared with interceptors outside libdispatch.
//===----------------------------------------------------------------------===//
#ifndef TSAN_INTERCEPTORS_LIBDISPATCH_H
#define TSAN_INTERCEPTORS_LIBDISPATCH_H

#include "tsan_defs.h"

// Declared here because tsan_dispatch_defs.h conflicts with the SDK dispatch
// headers that tsan_interceptors_mac.cpp includes.
typedef struct dispatch_queue_s* dispatch_queue_t;
typedef void (*dispatch_function_t)(void*);

namespace __tsan {

typedef struct {
  dispatch_queue_t queue;
  void* orig_context;
  dispatch_function_t orig_work;
  bool free_context_in_callback;
  bool submitted_synchronously;
  bool is_barrier_block;
  uptr non_queue_sync_object;
} block_context_t;

void dispatch_callback_wrap(void* param);
void invoke_block(void* param);

}  // namespace __tsan

#endif  // TSAN_INTERCEPTORS_LIBDISPATCH_H
