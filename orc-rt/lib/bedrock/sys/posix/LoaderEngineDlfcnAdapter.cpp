//===- LoaderEngineDlfcnAdapter.cpp ---------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LoaderEngineDlfcnAdapter implementation.
//
//===----------------------------------------------------------------------===//

#include "orc-rt/bedrock/sys/posix/LoaderEngineDlfcnAdapter.h"

#include "orc-rt/bedrock/Session.h"

#include "orc-rt-internal/support/StringExtras.h"

#include "orc-rt-c/support/Logging.h"

namespace orc_rt {

Error LoaderEngineDlfcnAdapter::Enable(LoaderEngine &LE) noexcept {
  Error Err = Error::success();
  SimpleSymbolTable ST;
  std::unique_ptr<LoaderEngine::Adapter> A(
      new LoaderEngineDlfcnAdapter(LE, ST, Err));
  if (Err)
    return Err;
  if ((Err = LE.session().addInstanceSymbols(std::move(ST))))
    return Err;
  LE.addAdapter(std::move(A));
  return Error::success();
}

LoaderEngineDlfcnAdapter::LoaderEngineDlfcnAdapter(LoaderEngine &LE,
                                                   SimpleSymbolTable &ST,
                                                   Error &Err) noexcept
    : DlfcnLoaderAdapter(ST, Err), LoaderEngine::Adapter(LE) {}

Expected<void *> LoaderEngineDlfcnAdapter::dlopenImpl(const char *Path,
                                                      int Mode) noexcept {
  ORC_RT_LOG(Info, LoaderAPIs,
             "LoaderEngineDlfcnAdapter %p: dlopen('" ORC_RT_LOG_PUB_S "', %i)",
             static_cast<void *>(this), Path, Mode);
  return make_error<StringError>((StringOutputStream()
                                  << "dlopen(" << Path << ", " << Mode
                                  << "): no such file")
                                     .str());
}

Error LoaderEngineDlfcnAdapter::dlcloseImpl(void *Handle) noexcept {
  ORC_RT_LOG(Info, LoaderAPIs, "LoaderEngineDlfcnAdapter %p: dlclose(%p)",
             static_cast<void *>(this), Handle);

  return make_error<StringError>(
      (StringOutputStream() << "dlclose(" << Handle << "): invalid handle")
          .str());
}

Expected<void *>
LoaderEngineDlfcnAdapter::dlsymImpl(void *Handle, const char *Symbol) noexcept {

  ORC_RT_LOG(Info, LoaderAPIs,
             "LoaderEngineDlfcnAdapter %p: dlsym(%p, " ORC_RT_LOG_PUB_S ")",
             static_cast<void *>(this), Handle, Symbol);

  return make_error<StringError>((StringOutputStream()
                                  << "dlsym(" << Handle << ", " << Symbol
                                  << "): invalid handle")
                                     .str());
}

Expected<bool>
LoaderEngineDlfcnAdapter::dladdrImpl(const void *Addr,
                                     orc_rt_Dl_info *Info) noexcept {
  ORC_RT_LOG(Info, LoaderAPIs, "LoaderEngineDlfcnAdapter %p: dladdr(%p, %p)",
             static_cast<void *>(this), Addr, Info);

  return false;
}

} // namespace orc_rt
