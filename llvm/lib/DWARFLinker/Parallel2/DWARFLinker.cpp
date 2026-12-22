//===- DWARFLinker.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/DWARFLinker/Parallel2/DWARFLinker.h"

using namespace llvm;
using namespace dwarf_linker;
using namespace dwarf_linker::parallel2;

namespace {

class DWARFLinkerImpl : public DWARFLinker {
public:
  explicit DWARFLinkerImpl(MessageHandlerTy WarningHandler)
      : WarningHandler(std::move(WarningHandler)) {}

  void addObjectFile(DWARFFile &File, ObjFileLoaderTy Loader,
                     CompileUnitHandlerTy OnCUDieLoaded) override {}

  Error link() override {
    // FIXME: Link the rest of the owl.
    WarningHandler("the parallel2 linker does not link debug info yet", "",
                   nullptr);
    return Error::success();
  }

  // None of the options are implemented yet. dsymutil warns about those that
  // its users can set, see warnAboutUnimplementedOptions() there.
  void setVerbosity(bool Verbose) override {}
  void setStatistics(bool Statistics) override {}
  void setVerifyInputDWARF(bool Verify) override {}
  void setNoODR(bool NoODR) override {}
  void setUpdateIndexTablesOnly(bool Update) override {}
  void setKeepFunctionForStatic(bool KeepFunctionForStatic) override {}
  void setNumThreads(unsigned NumThreads) override {}
  void addAccelTableKind(AccelTableKind Kind) override {}
  void setPrependPath(StringRef Ppath) override {}
  void setEstimatedObjfilesAmount(unsigned ObjFilesNum) override {}
  void
  setInputVerificationHandler(InputVerificationHandlerTy Handler) override {}
  void setSwiftInterfacesMap(SwiftInterfacesMapTy *Map) override {}
  void setObjectPrefixMap(ObjectPrefixMapTy *Map) override {}
  Error setTargetDWARFVersion(uint16_t TargetDWARFVersion) override {
    return Error::success();
  }
  void setThreadPool(ThreadPoolInterface *Pool) override {}

private:
  MessageHandlerTy WarningHandler;
};

} // namespace

std::unique_ptr<DWARFLinker>
DWARFLinker::createLinker(MessageHandlerTy ErrorHandler,
                          MessageHandlerTy WarningHandler) {
  return std::make_unique<DWARFLinkerImpl>(std::move(WarningHandler));
}
