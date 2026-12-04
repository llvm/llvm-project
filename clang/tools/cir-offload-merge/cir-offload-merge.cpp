//===-- cir-offload-merge/cir-offload-merge.cpp ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// \file
// This tool combines a host CIR module and its device CIR modules into a
// single module marked as an offload container (carrying the
// `cir.offload.container` unit attribute), and splits such a module back into
// its nested modules. Both can run in a single invocation, which keeps the
// container in memory.
//
//===----------------------------------------------------------------------===//

#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Transforms/Passes.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/InitAllDialects.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Option/OptionsStruct.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/WithColor.h"

#include <optional>
#include <string>

#define OPTIONS_STRUCT_DECL
#define OPTIONS_STRUCT_DEFS
#include "Opts.inc"

// The host/device role and language of a module come from the LangOptions
// that CIRGen records in cir.lowering_options.
static mlir::FailureOr<cir::LoweringOptionsAttr>
getLoweringOptions(mlir::ModuleOp moduleOp) {
  auto loweringOpts = moduleOp->getAttrOfType<cir::LoweringOptionsAttr>(
      cir::CIRDialect::getLoweringOptionsAttrName());
  if (!loweringOpts) {
    mlir::emitError(moduleOp.getLoc())
        << "expected '" << cir::CIRDialect::getLoweringOptionsAttrName()
        << "' attribute";
    return mlir::failure();
  }
  if (loweringOpts.getSyclIsDevice()) {
    mlir::emitError(moduleOp.getLoc(),
                    "SYCL compilations are not supported yet");
    return mlir::failure();
  }
  if (!loweringOpts.getCuda()) {
    mlir::emitError(moduleOp.getLoc(), "expected a CUDA or HIP compilation");
    return mlir::failure();
  }
  return loweringOpts;
}

static void setOffloadAttrs(mlir::ModuleOp moduleOp, llvm::StringRef name,
                            cir::OffloadKind offloadKind) {
  // LoweringPrepare names global initializers after the module, so keep the
  // name CIRGen gave it for split to restore.
  if (std::optional<llvm::StringRef> sourceName = moduleOp.getSymName())
    moduleOp->setAttr(
        cir::CIRDialect::getOffloadSourceNameAttrName(),
        mlir::StringAttr::get(moduleOp.getContext(), *sourceName));
  moduleOp.setSymName(name);
  moduleOp->setAttr(
      cir::CIRDialect::getOffloadKindAttrName(),
      cir::OffloadKindAttr::get(moduleOp.getContext(), offloadKind));
}

static mlir::OwningOpRef<mlir::ModuleOp>
combineInputs(mlir::MLIRContext &context,
              llvm::ArrayRef<llvm::StringRef> InputFileNames) {
  mlir::Location unknownLoc = mlir::UnknownLoc::get(&context);
  mlir::OwningOpRef<mlir::ModuleOp> hostModule;
  llvm::SmallVector<mlir::OwningOpRef<mlir::ModuleOp>> deviceModules;
  std::optional<bool> isHIP;

  for (llvm::StringRef fileName : InputFileNames) {
    mlir::OwningOpRef<mlir::ModuleOp> moduleOp =
        mlir::parseSourceFile<mlir::ModuleOp>(fileName,
                                              mlir::ParserConfig(&context));
    if (!moduleOp) {
      mlir::emitError(unknownLoc)
          << "failed to parse input file '" << fileName << "'";
      return {};
    }

    mlir::FailureOr<cir::LoweringOptionsAttr> loweringOpts =
        getLoweringOptions(*moduleOp);
    if (mlir::failed(loweringOpts))
      return {};

    // A CUDA host cannot be combined with HIP devices, or the other way round.
    if (!isHIP)
      isHIP = loweringOpts->getHip();
    if (loweringOpts->getHip() != *isHIP) {
      mlir::emitError(moduleOp->getLoc(),
                      "expected all inputs to be CUDA or all to be HIP");
      return {};
    }

    if (!loweringOpts->getCudaIsDevice()) {
      if (hostModule) {
        mlir::emitError(moduleOp->getLoc(), "expected exactly one host module");
        return {};
      }
      setOffloadAttrs(*moduleOp, "host", cir::OffloadKind::Host);
      hostModule = std::move(moduleOp);
      continue;
    }

    std::string deviceName =
        ("device_" + llvm::Twine(deviceModules.size())).str();
    setOffloadAttrs(*moduleOp, deviceName, cir::OffloadKind::Device);
    deviceModules.push_back(std::move(moduleOp));
  }

  if (!hostModule) {
    mlir::emitError(unknownLoc, "expected exactly one host module");
    return {};
  }
  if (deviceModules.empty()) {
    mlir::emitError(unknownLoc, "expected at least one device module");
    return {};
  }

  // The container verifier expects the host module first, followed by the
  // device modules.
  mlir::ModuleOp container = mlir::ModuleOp::create(unknownLoc);
  container->setAttr(cir::CIRDialect::getOffloadContainerAttrName(),
                     mlir::UnitAttr::get(&context));
  container.getBody()->push_back(hostModule.release());
  for (mlir::OwningOpRef<mlir::ModuleOp> &deviceModule : deviceModules)
    container.getBody()->push_back(deviceModule.release());
  return container;
}

// Runs the passes that need host and device code in one module. Raising the
// launches to cir.offload.launch lets stock sccp propagate launch arguments
// into kernels and stock symbol-dce erase kernels that are never launched.
static mlir::LogicalResult
runOffloadPasses(mlir::ModuleOp container,
                 const CIROffloadMergeOptions &Opts) {
  mlir::PassManager pm(container.getContext());
  // Argument propagation and dead kernel elimination both rest on the kernel
  // being closed, so disabling one disables both.
  pm.addPass(mlir::createOffloadRaisePass(!Opts.disable_cir_prop_kernel_args));
  pm.addPass(mlir::createMem2Reg());
  pm.addPass(mlir::createOffloadSCCPPass());
  pm.addPass(mlir::createSymbolDCEPass());
  if (!Opts.disable_cir_infer_launch_bounds)
    pm.addPass(mlir::createOffloadLaunchBoundsPropagationPass());
  if (!Opts.no_pointer_facts)
    pm.addPass(mlir::createOffloadPointerFactsPass());
  pm.addPass(mlir::createOffloadLowerPass());
  return pm.run(container);
}

static int writeModuleToOutput(mlir::ModuleOp moduleOp,
                               llvm::StringRef outputFileName,
                               bool emitBytecode) {
  // Type aliases are only printed for an operation without a parent.
  assert(!moduleOp->getParentOp() && "expected a top-level module");
  std::string errorMessage;
  std::unique_ptr<llvm::ToolOutputFile> outputFile = mlir::openOutputFile(
      outputFileName, &errorMessage, /*isText=*/!emitBytecode);
  if (!outputFile) {
    mlir::emitError(moduleOp.getLoc(), errorMessage);
    return 1;
  }

  if (emitBytecode) {
    if (mlir::failed(mlir::writeBytecodeToFile(moduleOp, outputFile->os()))) {
      mlir::emitError(moduleOp.getLoc(), "failed to write bytecode");
      return 1;
    }
  } else {
    mlir::OpPrintingFlags flags;
    flags.enableDebugInfo(/*enable=*/true, /*prettyForm=*/false);
    moduleOp->print(outputFile->os(), flags);
    outputFile->os() << '\n';
  }
  outputFile->keep();
  return 0;
}

// Undoes setOffloadAttrs.
static void restoreModule(mlir::ModuleOp moduleOp) {
  moduleOp->removeAttr(cir::CIRDialect::getOffloadKindAttrName());
  auto sourceName = moduleOp->getAttrOfType<mlir::StringAttr>(
      cir::CIRDialect::getOffloadSourceNameAttrName());
  if (!sourceName) {
    moduleOp.removeSymNameAttr();
    return;
  }
  moduleOp.setSymNameAttr(sourceName);
  moduleOp->removeAttr(cir::CIRDialect::getOffloadSourceNameAttrName());
}

// Follows the driver's naming of offload files: <stem>-<kind>-<triple>. The
// stem comes from the source file the module was compiled from.
static std::string getOutputBaseName(mlir::ModuleOp moduleOp, bool isHost,
                                     llvm::StringRef inputFileName,
                                     llvm::StringRef outputPrefix) {
  llvm::SmallString<128> baseName(outputPrefix);
  if (baseName.empty()) {
    auto sourceName = moduleOp->getAttrOfType<mlir::StringAttr>(
        cir::CIRDialect::getOffloadSourceNameAttrName());
    baseName = llvm::sys::path::parent_path(inputFileName);
    llvm::sys::path::append(
        baseName, llvm::sys::path::stem(sourceName ? sourceName.getValue()
                                                   : inputFileName));
  }

  auto loweringOpts = moduleOp->getAttrOfType<cir::LoweringOptionsAttr>(
      cir::CIRDialect::getLoweringOptionsAttrName());
  if (isHost)
    baseName += "-host";
  else if (!loweringOpts)
    baseName += "-device";
  else
    baseName += loweringOpts.getHip() ? "-hip" : "-cuda";

  if (auto triple = moduleOp->getAttrOfType<mlir::StringAttr>(
          cir::CIRDialect::getTripleAttrName())) {
    baseName += "-";
    baseName += triple.getValue();
  }
  return baseName.str().str();
}

static mlir::OwningOpRef<mlir::ModuleOp>
parseContainer(mlir::MLIRContext &context, llvm::StringRef inputFileName) {
  mlir::OwningOpRef<mlir::ModuleOp> container =
      mlir::parseSourceFile<mlir::ModuleOp>(inputFileName,
                                            mlir::ParserConfig(&context));
  if (!container) {
    mlir::emitError(mlir::UnknownLoc::get(&context))
        << "failed to parse input file '" << inputFileName << "'";
    return {};
  }
  if (!(*container)->hasAttr(cir::CIRDialect::getOffloadContainerAttrName())) {
    mlir::emitError(container->getLoc(),
                    "expected input to be an offload container");
    return {};
  }
  if (cir::isLinkedOffloadContainer(*container)) {
    mlir::emitError(container->getLoc(),
                    "expected a flat offload container; run cir-offload-lower");
    return {};
  }
  return container;
}

// Writes each nested module of the container to its own file. Modules that
// would get the same name, e.g. devices that only differ in their arch, get
// their index among those modules appended.
static int splitContainer(mlir::ModuleOp container,
                          llvm::StringRef inputFileName,
                          llvm::StringRef outputPrefix, bool emitBytecode) {
  // The container verifier guarantees the host module comes first.
  llvm::SmallVector<std::pair<mlir::ModuleOp, std::string>> outputs;
  llvm::StringMap<unsigned> numUses;
  for (mlir::ModuleOp nestedModule : container.getOps<mlir::ModuleOp>()) {
    std::string baseName = getOutputBaseName(nestedModule, outputs.empty(),
                                             inputFileName, outputPrefix);
    ++numUses[baseName];
    outputs.emplace_back(nestedModule, std::move(baseName));
  }

  llvm::StringMap<unsigned> nextIndex;
  for (auto &[nestedModule, baseName] : outputs) {
    std::string outputFileName = baseName;
    if (numUses[baseName] > 1)
      outputFileName += "-" + std::to_string(nextIndex[baseName]++);
    outputFileName += emitBytecode ? ".cirbc" : ".cir";

    nestedModule->remove();
    mlir::OwningOpRef<mlir::ModuleOp> detachedModule(nestedModule);
    restoreModule(*detachedModule);
    if (int errorCode =
            writeModuleToOutput(*detachedModule, outputFileName, emitBytecode))
      return errorCode;
  }
  return 0;
}

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  llvm::BumpPtrAllocator Alloc;
  CIROffloadMergeOptions Opts;
  llvm::SmallVector<llvm::StringRef> InputFileNames;
  if (llvm::Error E =
          llvm::opt::parseToolArgs(Opts, argc, argv, Alloc, InputFileNames)) {
    llvm::WithColor::error(llvm::errs(), "cir-offload-merge")
        << llvm::toString(std::move(E)) << '\n';
    return 1;
  }
  if (Opts.help) {
    CIROffloadMergeOptions::optTable().printHelp(
        llvm::outs(), "cir-offload-merge [options] <input files>",
        "CIR host-device offload merge");
    return 0;
  }

  mlir::DialectRegistry registry;
  cir::registerAllDialects(registry);
  mlir::MLIRContext context(registry);
  context.loadDialect<cir::CIRDialect>();
  mlir::Location unknownLoc = mlir::UnknownLoc::get(&context);

  if (!Opts.combine && !Opts.split) {
    mlir::emitError(unknownLoc, "expected -combine or -split");
    return 1;
  }
  if (InputFileNames.empty()) {
    mlir::emitError(unknownLoc, "no input files");
    return 1;
  }

  if (!Opts.combine && InputFileNames.size() != 1) {
    mlir::emitError(unknownLoc, "split mode expects exactly one input");
    return 1;
  }
  // The default names could overwrite the inputs.
  if (Opts.combine && Opts.split && Opts.o.empty()) {
    mlir::emitError(unknownLoc, "-combine with -split requires -o");
    return 1;
  }

  mlir::OwningOpRef<mlir::ModuleOp> container =
      Opts.combine ? combineInputs(context, InputFileNames)
                   : parseContainer(context, InputFileNames.front());
  if (!container)
    return 1;
  if (Opts.combine && mlir::failed(mlir::verify(*container))) {
    mlir::emitError(container->getLoc(), "failed to verify combined module");
    return 1;
  }
  if (Opts.opt && mlir::failed(runOffloadPasses(*container, Opts))) {
    mlir::emitError(container->getLoc(), "offload passes failed");
    return 1;
  }

  if (Opts.split)
    return splitContainer(*container, InputFileNames.front(), Opts.o,
                          Opts.emit_bytecode);
  return writeModuleToOutput(*container, Opts.o.empty() ? "-" : Opts.o,
                             Opts.emit_bytecode);
}
