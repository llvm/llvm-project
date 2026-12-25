//===- LoaderEngineDlfcnAdapter.h -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// DlfcnLoaderAdapter for LoaderEngine.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_SYS_POSIX_LOADERENGINEDLFCNADAPTER_H
#define ORC_RT_BEDROCK_SYS_POSIX_LOADERENGINEDLFCNADAPTER_H

#include "orc-rt/bedrock/LoaderEngine.h"
#include "orc-rt/bedrock/sys/posix/DlfcnLoaderAdapter.h"

namespace orc_rt {

class LoaderEngineDlfcnAdapter final : public DlfcnLoaderAdapter,
                                       public LoaderEngine::Adapter {
public:
  /// Construct an instance and attach it to the given LoaderEngine.
  static Error Enable(LoaderEngine &LE) noexcept;

private:
  LoaderEngineDlfcnAdapter(LoaderEngine &LE, SimpleSymbolTable &ST,
                           Error &Err) noexcept;

  Expected<void *> dlopenImpl(const char *Path, int Mode) noexcept override;
  Error dlcloseImpl(void *Handle) noexcept override;
  Expected<void *> dlsymImpl(void *Handle,
                             const char *Symbol) noexcept override;
  Expected<bool> dladdrImpl(const void *Addr,
                            orc_rt_Dl_info *Info) noexcept override;
};

} // namespace orc_rt

#endif // ORC_RT_BEDROCK_SYS_POSIX_LOADERENGINEDLFCNADAPTER_H
