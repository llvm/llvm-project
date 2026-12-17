//===- LoaderEngine.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Contains the implementation of APIs in the orc-rt/bedrock/LoaderEngine.h
// header.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/LoaderEngine.h"

#include "orc-rt-c/support/Logging.h"

namespace orc_rt {

LoaderEngine::LoaderEngine() {
  ORC_RT_LOG(Info, LoaderAPIs, "LoaderEngine %p constructed", this);
}

LoaderEngine::~LoaderEngine() {
  ORC_RT_LOG(Info, LoaderAPIs, "LoaderEngine %p destroyed", this);
}

} // namespace orc_rt
