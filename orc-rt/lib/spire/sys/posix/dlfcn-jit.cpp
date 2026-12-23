//===- dlfcn-jit.cpp - dlfcn.h APIs for JIT'd code ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Forwards the dlfcn-jit.h APIs to the session's DlfcnLoaderAdapter, through
// its C API.
//
//===----------------------------------------------------------------------===//

#include "orc-rt-c/spire/sys/posix/dlfcn-jit.h"

#include "orc-rt-c/bedrock/sys/posix/DlfcnLoaderAdapter.h"

extern "C" {

// Defined by the session that registers the adapter (see
// DlfcnLoaderAdapter.h). Its address is the adapter's
// orc_rt_DlfcnLoaderAdapterRef.
extern struct orc_rt_OpaqueDlfcnLoaderAdapter
    ORC_RT_DLFCN_LOADER_ADAPTER_INSTANCE;

void *orc_rt_dlopen(const char *path, int mode) noexcept {
  return orc_rt_DlfcnLoaderAdapter_dlopen(&ORC_RT_DLFCN_LOADER_ADAPTER_INSTANCE,
                                          path, mode);
}

int orc_rt_dlclose(void *handle) noexcept {
  return orc_rt_DlfcnLoaderAdapter_dlclose(
      &ORC_RT_DLFCN_LOADER_ADAPTER_INSTANCE, handle);
}

void *orc_rt_dlsym(void *handle, const char *symbol) noexcept {
  return orc_rt_DlfcnLoaderAdapter_dlsym(&ORC_RT_DLFCN_LOADER_ADAPTER_INSTANCE,
                                         handle, symbol);
}

int orc_rt_dladdr(const void *addr, orc_rt_Dl_info *info) noexcept {
  return orc_rt_DlfcnLoaderAdapter_dladdr(&ORC_RT_DLFCN_LOADER_ADAPTER_INSTANCE,
                                          addr, info);
}

char *orc_rt_dlerror(void) noexcept {
  return orc_rt_DlfcnLoaderAdapter_dlerror(
      &ORC_RT_DLFCN_LOADER_ADAPTER_INSTANCE);
}

} // extern "C"
