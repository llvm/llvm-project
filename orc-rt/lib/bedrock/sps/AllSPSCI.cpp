//===- AllSPSCI.cpp -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementation of sps::ci::addAll.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/sps/AllSPSCI.h"
#include "orc-rt/bedrock/sps/CallSPSCI.h"
#include "orc-rt/bedrock/sps/DWARFEHFrameRegistrarSPSCI.h"
#include "orc-rt/bedrock/sps/GDBJITRegistrarSPSCI.h"
#include "orc-rt/bedrock/sps/LoaderEngineSPSCI.h"
#include "orc-rt/bedrock/sps/MemoryAccessSPSCI.h"
#include "orc-rt/bedrock/sps/NativeDylibManagerSPSCI.h"
#include "orc-rt/bedrock/sps/SessionSPSCI.h"
#include "orc-rt/bedrock/sps/SimpleNativeMemoryMapSPSCI.h"
#include "orc-rt/bedrock/sps/StandaloneMachOUnwindInfoRegistrarSPSCI.h"
#include "orc-rt/bedrock/sps/sys/posix/LoaderEngineDlfcnAdapterSPSCI.h"

namespace orc_rt::sps::ci {

Error addAll(SimpleSymbolTable &ST) {
  using AdderFn = Error (*)(SimpleSymbolTable &);
  AdderFn Adders[] = {
      addCall,
      addGDBJITRegistrar,
      addLoaderEngine,
      addMemoryAccess,
      addNativeDylibManager,
      addSession,
      addSimpleNativeMemoryMap,
      addLoaderEngineDlfcnAdapter,
#if defined(__APPLE__)
      // DWARFEHFrameRegistrar is also built on Darwin, but
      // StandaloneMachOUnwindInfoRegistrar is preferred there.
      addStandaloneMachOUnwindInfoRegistrar,
#elif defined(__linux__)
      addDWARFEHFrameRegistrar,
#endif
  };

  for (auto *Adder : Adders)
    if (auto Err = Adder(ST))
      return Err;

  return Error::success();
}

} // namespace orc_rt::sps::ci
