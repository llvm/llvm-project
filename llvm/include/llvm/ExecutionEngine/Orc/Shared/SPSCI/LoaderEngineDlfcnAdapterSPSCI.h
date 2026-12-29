//===- LoaderEngineDlfcnAdapterSPSCI.h - SPS CI for dlfcn -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// SPS controller-interface descriptors for the ORC runtime's
// LoaderEngineDlfcnAdapter interface. The adapter implements POSIX's dlfcn.h
// interface, but the ORC runtime provides it on all targets.
//
// See CallSPSCI.h for a description of the descriptor scheme.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_EXECUTIONENGINE_ORC_SHARED_SPSCI_LOADERENGINEDLFCNADAPTERSPSCI_H
#define LLVM_EXECUTIONENGINE_ORC_SHARED_SPSCI_LOADERENGINEDLFCNADAPTERSPSCI_H

#include "llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/ExecutionEngine/Orc/Shared/SimplePackedSerialization.h"
#include "llvm/ExecutionEngine/Orc/Shared/SymbolNameSpec.h"

namespace llvm::orc::rt::sps_ci {

/// Attach a dlfcn adapter to the given executor-side LoaderEngine instance
/// (see LoaderEngineCreate). The adapter is owned by the LoaderEngine.
struct LoaderEngineDlfcnAdapterEnable {
  static constexpr SymbolNameSpec Name = SymbolNameSpec::c(
      "orc_rt_ci_sps_sys_posix_LoaderEngineDlfcnAdapter_enable");
  using SPSSig = shared::SPSError(shared::SPSExecutorAddr);
};

} // namespace llvm::orc::rt::sps_ci

#endif // LLVM_EXECUTIONENGINE_ORC_SHARED_SPSCI_LOADERENGINEDLFCNADAPTERSPSCI_H
