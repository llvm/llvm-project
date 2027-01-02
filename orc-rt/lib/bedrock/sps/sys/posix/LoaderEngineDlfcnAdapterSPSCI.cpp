//===- LoaderEngineDlfcnAdapterSPSCI.cpp ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// SPS Controller Interface implementation for a LoaderEngine-based
// DlfcnLoaderAdapter.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/sps/sys/posix/LoaderEngineDlfcnAdapterSPSCI.h"

#include "orc-rt/bedrock/sys/posix/LoaderEngineDlfcnAdapter.h"

namespace orc_rt::sps::ci {

// The new instance is owned by the calling Session, which is passed to every
// wrapper.
extern "C" ORC_RT_SPS_WRAPPER_SIG(
    orc_rt_ci_sps_sys_posix_LoaderEngineDlfcnAdapter_enable) {
  SPSWrapperFunction<SPSError(SPSExecutorAddr)>::handle(
      S, ArgBytes, Return, CallId,
      [](move_only_function<void(Error)> Return, LoaderEngine *LE) noexcept {
        Return(LoaderEngineDlfcnAdapter::Enable(*LE));
      });
}

static std::pair<SymbolNameSpec, const void *>
    orc_rt_ci_LoaderEngineDlfcnAdapter_sps_interface[] = {ORC_RT_SYMTAB_C_PAIR(
        orc_rt_ci_sps_sys_posix_LoaderEngineDlfcnAdapter_enable)};

Error addLoaderEngineDlfcnAdapter(SimpleSymbolTable &ST) {
  return ST.addUnique(orc_rt_ci_LoaderEngineDlfcnAdapter_sps_interface);
}

} // namespace orc_rt::sps::ci
