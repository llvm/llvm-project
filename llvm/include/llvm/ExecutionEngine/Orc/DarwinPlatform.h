//===--DarwinPlatform.h - Utilities for executing MachO in Orc --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Utilities for executing JIT'd MachO in Orc.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_EXECUTIONENGINE_ORC_DARWINPLATFORM_H
#define LLVM_EXECUTIONENGINE_ORC_DARWINPLATFORM_H

#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/Support/Error.h"

namespace llvm::orc {

class ObjectLinkingLayer;

/// Mediates between Darwin and ExecutionSession state.
class LLVM_ABI DarwinPlatform : public Platform {
public:
  static Expected<std::unique_ptr<DarwinPlatform>>
  Create(ObjectLinkingLayer &ObjLinkingLayer, JITDylib &PlatformJD,
         std::unique_ptr<MemoryBuffer> SPIREArchive);

  Error setupJITDylib(JITDylib &JD) override;

  Error teardownJITDylib(JITDylib &JD) override;
  Error notifyAdding(ResourceTracker &RT,
                     const MaterializationUnit &MU) override;
  Error notifyRemoving(ResourceTracker &RT) override;

private:
  class LLVM_ABI DarwinPlatformPlugin;

  DarwinPlatform(ObjectLinkingLayer &ObjLinkingLayer, JITDylib &PlatformJD,
                 ExecutorAddr LoaderEngineInstance, Error &Err);

  ObjectLinkingLayer &ObjLinkingLayer;
  ExecutorAddr LoaderEngineInstance;
};

} // namespace llvm::orc

#endif // LLVM_EXECUTIONENGINE_ORC_DARWINPLATFORM_H
