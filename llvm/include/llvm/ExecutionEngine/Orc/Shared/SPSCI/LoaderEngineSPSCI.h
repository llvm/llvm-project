//===-- LoaderEngineSPSCI.h - SPS CI for the ORC runtime loader -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// SPS controller-interface descriptors for the ORC runtime's LoaderEngine
// interface.
//
// See CallSPSCI.h for a description of the descriptor scheme.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_EXECUTIONENGINE_ORC_SHARED_SPSCI_LOADERENGINESPSCI_H
#define LLVM_EXECUTIONENGINE_ORC_SHARED_SPSCI_LOADERENGINESPSCI_H

#include "llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/ExecutionEngine/Orc/Shared/SimplePackedSerialization.h"
#include "llvm/ExecutionEngine/Orc/Shared/SymbolNameSpec.h"

namespace llvm::orc::rt::sps_ci {

/// Create the executor-side LoaderEngine instance; returns its address. The
/// instance is owned by the ORC runtime Session, and lives until the Session
/// shuts down. At most one instance may be created per Session.
struct LoaderEngineCreate {
  static constexpr SymbolNameSpec Name =
      SymbolNameSpec::c("orc_rt_ci_sps_LoaderEngine_create");
  using SPSSig = shared::SPSExpected<shared::SPSExecutorAddr>();
};

} // namespace llvm::orc::rt::sps_ci

#endif // LLVM_EXECUTIONENGINE_ORC_SHARED_SPSCI_LOADERENGINESPSCI_H
