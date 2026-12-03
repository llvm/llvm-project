//===----------- LoaderEngine.h - Load orc-rt images ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LoaderEngine class and related APIs.
//
//===----------------------------------------------------------------------===//

#ifndef ORC_RT_BEDROCK_LOADERENGINE_H
#define ORC_RT_BEDROCK_LOADERENGINE_H

#include "orc-rt/bedrock/Service.h"

namespace orc_rt {

class LoaderEngine {
public:
  LoaderEngine();
  ~LoaderEngine();
  LoaderEngine(const LoaderEngine &) = delete;
  LoaderEngine &operator=(const LoaderEngine &) = delete;
};

} // namespace orc_rt

#endif // ORC_RT_BEDROCK_LOADERENGINE_H
