//===-------- RuntimeState.h -------------------------------------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBACCTARGET_RUNTIMESTATE_H_
#define _LIBACCTARGET_RUNTIMESTATE_H_

#include "PluginManager.h"

namespace llvm::acc::target {
extern PluginManager *PM;

inline PluginManager &getPM() {
  if (!PM)
    REPORT_FATAL() << "The OpenACC plugin manager is not initialized.";
  return *PM;
}

/// Initialize the OpenACC runtime.
void initRuntime(bool InitAllDevices);

/// Deinitialize the OpenACC runtime.
void deinitRuntime();

/// Register the device images in \p Desc.
void registerLib(__tgt_bin_desc *Desc);

/// Unregister the device images in \p Desc.
void unregisterLib(__tgt_bin_desc *Desc);
} // namespace llvm::acc::target

#endif // _LIBACCTARGET_RUNTIMESTATE_H_
