/*===------------ dlfcn-jit.h - POSIX dlfcn.h JIT APIs ------------*- C -*-===*\
|*                                                                            *|
|* Part of the LLVM Project, under the Apache License v2.0 with LLVM          *|
|* Exceptions.                                                                *|
|* See https://llvm.org/LICENSE.txt for license information.                  *|
|* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception                    *|
|*                                                                            *|
|*===----------------------------------------------------------------------===*|
|*                                                                            *|
|* Substitutes for the dlfcn.h APIs (dlopen, dlclose, dlsym, dladdr, and      *|
|* dlerror) for JIT'd code. They are intended to be aliased to the usual      *|
|* names, so that JIT'd code calling dlopen etc. is served by the ORC         *|
|* runtime.                                                                   *|
|*                                                                            *|
|* Each call forwards to the session's DlfcnLoaderAdapter, reached through    *|
|* the ORC_RT_DLFCN_LOADER_ADAPTER_INSTANCE symbol (see                       *|
|* orc-rt-c/bedrock/sys/posix/DlfcnLoaderAdapter.h). These APIs therefore     *|
|* link only when JIT-linked into a session that has registered an adapter,   *|
|* and behave as that adapter's dlfcn operations do.                          *|
|*                                                                            *|
\*===----------------------------------------------------------------------===*/

#ifndef ORC_RT_C_SPIRE_SYS_POSIX_DLFCN_JIT_H
#define ORC_RT_C_SPIRE_SYS_POSIX_DLFCN_JIT_H

#include "orc-rt-c/bedrock/sys/posix/dlfcn-types.h"
#include "orc-rt-c/support/Compiler.h"

ORC_RT_C_EXTERN_C_BEGIN

ORC_RT_C_EXPORT void *orc_rt_dlopen(const char *path,
                                    int mode) ORC_RT_C_NOTHROW;
ORC_RT_C_EXPORT int orc_rt_dlclose(void *handle) ORC_RT_C_NOTHROW;
ORC_RT_C_EXPORT void *orc_rt_dlsym(void *handle,
                                   const char *symbol) ORC_RT_C_NOTHROW;
ORC_RT_C_EXPORT int orc_rt_dladdr(const void *addr,
                                  orc_rt_Dl_info *info) ORC_RT_C_NOTHROW;
ORC_RT_C_EXPORT char *orc_rt_dlerror(void) ORC_RT_C_NOTHROW;

ORC_RT_C_EXTERN_C_END

#endif /* ORC_RT_C_SPIRE_SYS_POSIX_DLFCN_JIT_H */
