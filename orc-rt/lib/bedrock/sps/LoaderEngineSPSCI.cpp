//===- LoaderEngineSPSCI.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// SPS Controller Interface implementation for LoaderEngine.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/sps/LoaderEngineSPSCI.h"

#include "orc-rt/bedrock/LoaderEngine.h"
#include "orc-rt/bedrock/Session.h"

#include <memory>

namespace orc_rt::sps::ci {

static Expected<LoaderEngine *> createLoaderEngine(Session &S) noexcept {
  auto LE = std::make_unique<LoaderEngine>(S);
  auto LEPtr = LE.get();

  // Publish the instance before handing over ownership: if the name is
  // already taken (i.e. create was called before) then LE is destroyed
  // here, and no reference to it escapes.
  std::pair<SymbolNameSpec, const void *> InstanceSymbol[] = {
      {SymbolNameSpec::c("orc_rt_LoaderEngine_Instance"), LEPtr}};
  if (auto Err = S.addInstanceSymbols(InstanceSymbol))
    return Err;

  // Calls from the controller hold a keepalive, so the Session cannot
  // have started shutting down yet: this callback will run (destroying
  // the instance) when it does.
  //
  // FIXME: LoaderEngine may become a Service, at which point this should
  //        use Session::createService instead of an on-shutdown callback.
  S.addOnShutdown([LE = std::move(LE)]() mutable noexcept { LE.reset(); });

  return LEPtr;
}

// The new instance is owned by the calling Session, which is passed to every
// wrapper.
extern "C" ORC_RT_SPS_WRAPPER_SIG(orc_rt_ci_sps_LoaderEngine_create) {
  assert(S && "Session pointer must not be null");
  SPSWrapperFunction<SPSExpected<SPSExecutorAddr>()>::handle(
      S, ArgBytes, Return, CallId,
      [S](move_only_function<void(Expected<void *>)> Return) {
        Return(createLoaderEngine(*unwrap(S)));
      });
}

static std::pair<SymbolNameSpec, const void *>
    orc_rt_ci_LoaderEngine_sps_interface[] = {
        ORC_RT_SYMTAB_C_PAIR(orc_rt_ci_sps_LoaderEngine_create)};

Error addLoaderEngine(SimpleSymbolTable &ST) {
  return ST.addUnique(orc_rt_ci_LoaderEngine_sps_interface);
}

} // namespace orc_rt::sps::ci
