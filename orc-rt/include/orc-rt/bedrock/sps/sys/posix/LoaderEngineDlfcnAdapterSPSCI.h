//===- LoaderEngineDlfcnAdapterSPSCI.h --------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// SPS Controller Interface registration for LoaderEngineDlfcnAdapter.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_SPS_SYS_POSIX_LOADERENGINEDLFCNADAPTERSPSCI_H
#define ORC_RT_BEDROCK_SPS_SYS_POSIX_LOADERENGINEDLFCNADAPTERSPSCI_H

#include "orc-rt/bedrock/SimpleSymbolTable.h"
#include "orc-rt/support/sps/SPSWrapperFunction.h"

ORC_RT_SPS_WRAPPER_DECL(orc_rt_ci_sps_sys_posix_LoaderEngineDlfcnAdapter_enable)

namespace orc_rt::sps::ci {

/// Add the LoaderEngineDlfcnAdapter SPS interface to the controller
/// interface.
Error addLoaderEngineDlfcnAdapter(SimpleSymbolTable &ST);

} // namespace orc_rt::sps::ci

#endif // ORC_RT_BEDROCK_SPS_SYS_POSIX_LOADERENGINEDLFCNADAPTERSPSCI_H
