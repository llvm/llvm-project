//===------ DarwinPlatform.cpp - Utilities for executing MachO in Orc -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/DarwinPlatform.h"

#include "llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/ExecutionEngine/Orc/RecordProxy.h"
#include "llvm/ExecutionEngine/Orc/SPSProxySpec.h"
#include "llvm/ExecutionEngine/Orc/Shared/SPSCI/LoaderEngineDlfcnAdapterSPSCI.h"
#include "llvm/ExecutionEngine/Orc/Shared/SPSCI/LoaderEngineSPSCI.h"

#define DEBUG_TYPE "darwin_platform"

namespace llvm::orc {

class DarwinPlatformPlugin : public ObjectLinkingLayer::Plugin {
public:
  DarwinPlatformPlugin(DarwinPlatform &DP) {}

  void modifyPassConfig(MaterializationResponsibility &MR,
                        jitlink::LinkGraph &G,
                        jitlink::PassConfiguration &Config) override {}

  // FIXME: We should be tentatively tracking scraped sections and discarding
  // if the MR fails.
  Error notifyFailed(MaterializationResponsibility &MR) override {
    return Error::success();
  }

  Error notifyRemovingResources(JITDylib &JD, ResourceKey K) override {
    return Error::success();
  }

  void notifyTransferringResources(JITDylib &JD, ResourceKey DstKey,
                                   ResourceKey SrcKey) override {}
};

Expected<std::unique_ptr<DarwinPlatform>>
DarwinPlatform::Create(ObjectLinkingLayer &ObjLinkingLayer,
                       JITDylib &PlatformJD,
                       std::unique_ptr<MemoryBuffer> SPIREArchive) {

  assert(SPIREArchive && "SPIREArchive cannot be null");

  auto &ES = ObjLinkingLayer.getExecutionSession();

  // Do any controller-side work that may fail before calling into the
  // executor: the executor-side objects created below can't be removed, so a
  // failure after creating them would leave them orphaned.
  auto SPIREArchiveGenerator = StaticLibraryDefinitionGenerator::Create(
      ObjLinkingLayer, std::move(SPIREArchive));
  if (!SPIREArchiveGenerator)
    return SPIREArchiveGenerator.takeError();

  Proxy<Expected<ExecutorAddr>()> CreateLoaderEngine;
  Proxy<Error(ExecutorAddr)> EnableDlfcnLoaderAdapter;
  if (auto Err = lookupAndApply(
          ES.getBootstrapJITDylib(),
          {recordProxy<sps::ProxySpec<rt::sps_ci::LoaderEngineCreate>>(
               &CreateLoaderEngine),
           recordProxy<
               sps::ProxySpec<rt::sps_ci::LoaderEngineDlfcnAdapterEnable>>(
               &EnableDlfcnLoaderAdapter)}))
    return std::move(Err);

  // Create the executor-side LoaderEngine.
  auto LoaderEngineInstance = CreateLoaderEngine(ES);
  if (!LoaderEngineInstance)
    return LoaderEngineInstance.takeError();

  // Attach the dlfcn adapter to the LoaderEngine.
  if (auto Err = EnableDlfcnLoaderAdapter(ES, *LoaderEngineInstance))
    return std::move(Err);

  // Add the SPIRE archive to the Platform JITDylib.
  PlatformJD.addGenerator(std::move(*SPIREArchiveGenerator));

  Error Err = Error::success();
  std::unique_ptr<DarwinPlatform> P(new DarwinPlatform(
      ObjLinkingLayer, PlatformJD, *LoaderEngineInstance, Err));
  if (Err)
    return std::move(Err);
  return std::move(P);
}

DarwinPlatform::DarwinPlatform(ObjectLinkingLayer &ObjLinkingLayer,
                               JITDylib &PlatformJD,
                               ExecutorAddr LoaderEngineInstance, Error &Err)
    : ObjLinkingLayer(ObjLinkingLayer),
      LoaderEngineInstance(LoaderEngineInstance) {
  ErrorAsOutParameter _(Err);
  LLVM_DEBUG({
    dbgs() << "Created DarwinPlatform with LoaderEngine instance at "
           << LoaderEngineInstance << "\n";
  });
}

Error DarwinPlatform::setupJITDylib(JITDylib &JD) { return Error::success(); }

Error DarwinPlatform::teardownJITDylib(JITDylib &JD) {
  return Error::success();
}

Error DarwinPlatform::notifyAdding(ResourceTracker &RT,
                                   const MaterializationUnit &MU) {
  return Error::success();
}

Error DarwinPlatform::notifyRemoving(ResourceTracker &RT) {
  return Error::success();
}

} // namespace llvm::orc
