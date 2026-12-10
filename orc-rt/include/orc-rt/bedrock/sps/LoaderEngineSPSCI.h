//===---------- LoaderEngineSPSCI.h -- LoaderEngine SPS CI ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// SPS Controller Interface registration for LoaderEngine.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_SPS_LOADERENGINESPSCI_H
#define ORC_RT_BEDROCK_SPS_LOADERENGINESPSCI_H

#include "orc-rt/bedrock/SimpleSymbolTable.h"
#include "orc-rt/support/sps/SPSWrapperFunction.h"

ORC_RT_SPS_WRAPPER_DECL(orc_rt_ci_sps_LoaderEngine_create)

namespace orc_rt::sps::ci {

/// Add the LoaderEngine SPS interface to the controller interface.
///
/// The interface currently consists of a create function, which constructs a
/// new LoaderEngine, publishes it as the orc_rt_LoaderEngine_Instance instance
/// symbol, transfers ownership of it to the calling Session (it is destroyed
/// when the Session shuts down), and returns its address.
///
/// Since the instance symbol name is fixed, create may succeed at most once
/// per Session: later calls return an error.
Error addLoaderEngine(SimpleSymbolTable &ST);

} // namespace orc_rt::sps::ci

#endif // ORC_RT_BEDROCK_SPS_LOADERENGINESPSCI_H
