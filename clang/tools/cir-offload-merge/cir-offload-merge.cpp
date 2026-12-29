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
// its nested modules.
//
//===----------------------------------------------------------------------===//

#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/FileUtilities.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/InitAllDialects.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Option/OptionsStruct.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/WithColor.h"

#include <functional>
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

// Makes the replacer map each named record with getNew. It does not look into
// named records, so recursive ones need no special care.
static void
replaceNamedRecords(mlir::AttrTypeReplacer &replacer,
                    std::function<cir::RecordType(cir::RecordType)> getNew) {
  using Result = std::optional<std::pair<mlir::Type, mlir::WalkResult>>;
  replacer.addReplacement([getNew](cir::RecordType record) -> Result {
    if (!record.getName())
      return std::nullopt;
    return {{getNew(record), mlir::WalkResult::skip()}};
  });
  // The generic replacement cannot rebuild a function type that returns void.
  replacer.addReplacement([&replacer](cir::FuncType func) -> Result {
    auto inputs = llvm::map_to_vector(func.getInputs(), [&](mlir::Type type) {
      return replacer.replace(type);
    });
    return {{func.clone(inputs, replacer.replace(func.getReturnType())),
             mlir::WalkResult::skip()}};
  });
}

static void replaceInModule(mlir::AttrTypeReplacer &replacer,
                            mlir::ModuleOp moduleOp) {
  replacer.recursivelyReplaceElementsIn(moduleOp, /*replaceAttrs=*/true,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/true);
}

static llvm::SetVector<cir::RecordType>
collectNamedRecords(mlir::ModuleOp moduleOp) {
  llvm::SetVector<cir::RecordType> records;
  mlir::AttrTypeReplacer collector;
  replaceNamedRecords(collector, [&](cir::RecordType record) {
    records.insert(record);
    return record;
  });
  replaceInModule(collector, moduleOp);
  // The list grows while the members are visited.
  for (size_t i = 0; i < records.size(); ++i)
    for (mlir::Type member : records[i].getMembers())
      collector.replace(member);
  return records;
}

static cir::RecordType getIncompleteRecord(cir::RecordType record,
                                           const llvm::Twine &name) {
  auto nameAttr = mlir::StringAttr::get(record.getContext(), name);
  if (record.isUnion())
    return cir::UnionType::get(record.getContext(), nameAttr);
  return cir::StructType::get(record.getContext(), nameAttr, record.isClass());
}

static mlir::Type getUnionPadding(cir::RecordType record) {
  auto unionType = mlir::dyn_cast<cir::UnionType>(record);
  return unionType ? unionType.getPadding() : mlir::Type();
}

// Prints the body of a record, or nothing if it is incomplete. The records in
// it are printed by name only.
static std::string printBody(cir::RecordType record) {
  std::string body;
  if (record.isIncomplete())
    return body;
  mlir::AttrTypeReplacer toNames;
  replaceNamedRecords(toNames, [](cir::RecordType member) {
    return getIncompleteRecord(member, member.getName().getValue() + "?");
  });
  llvm::raw_string_ostream os(body);
  os << record.getPacked() << ' ' << getUnionPadding(record);
  for (auto [member, kind] :
       llvm::zip_equal(record.getMembers(), record.getMemberKinds()))
    os << ' ' << static_cast<int>(kind) << ' ' << toNames.replace(member);
  return body;
}

// A context holds one body per record name, but host and device may give a
// name different bodies: unnamed records are numbered per compilation, and
// members can depend on __CUDA_ARCH__. Renames the records whose name has
// another body in containerBodies, and the records that refer to them, to
// <name>.<module name>. Then adds the records to containerBodies.
static void
renameClashingRecords(mlir::ModuleOp moduleOp,
                      llvm::StringMap<std::string> &containerBodies) {
  llvm::SetVector<cir::RecordType> records = collectNamedRecords(moduleOp);
  llvm::DenseSet<mlir::Type> clashes;
  for (cir::RecordType record : records) {
    std::string body = printBody(record);
    std::string &existing = containerBodies[record.getName().getValue()];
    if (existing.empty())
      existing = body;
    else if (!body.empty() && body != existing)
      clashes.insert(record);
  }
  if (clashes.empty())
    return;

  llvm::DenseMap<mlir::StringAttr, mlir::StringAttr> newNames;
  llvm::DenseMap<cir::RecordType, cir::RecordType> newRecords;
  for (cir::RecordType record : records) {
    mlir::AttrTypeWalker walker;
    walker.addWalk([&](mlir::Type type) {
      return clashes.contains(type) ? mlir::WalkResult::interrupt()
                                    : mlir::WalkResult::advance();
    });
    if (!walker.walk(record).wasInterrupted())
      continue;
    std::string name = record.getName().str();
    do {
      name += ("." + *moduleOp.getSymName()).str();
    } while (containerBodies.contains(name));
    // Later modules cannot share a renamed record.
    containerBodies[name] = "renamed";
    newRecords[record] = getIncompleteRecord(record, name);
    newNames[record.getName()] = newRecords[record].getName();
  }

  mlir::AttrTypeReplacer replacer;
  replaceNamedRecords(replacer, [&](cir::RecordType record) {
    return newRecords.lookup_or(record, record);
  });
  for (auto [record, newRecord] : newRecords) {
    if (record.isIncomplete())
      continue;
    auto members =
        llvm::map_to_vector(record.getMembers(), [&](mlir::Type member) {
          return replacer.replace(member);
        });
    cir::RecordType(newRecord).complete(members, record.getPacked(),
                                        getUnionPadding(record),
                                        record.getMemberKinds());
  }
  replaceInModule(replacer, moduleOp);

  // The record layouts are looked up by record name.
  llvm::StringRef layoutsName = cir::CIRDialect::getRecordLayoutsAttrName();
  if (auto layouts =
          moduleOp->getAttrOfType<mlir::DictionaryAttr>(layoutsName)) {
    mlir::NamedAttrList renamed;
    for (mlir::NamedAttribute layout : layouts)
      renamed.append(newNames.lookup_or(layout.getName(), layout.getName()),
                     layout.getValue());
    moduleOp->setAttr(layoutsName,
                      renamed.getDictionary(moduleOp.getContext()));
  }
}

// Operations cannot change context, so go through bytecode.
static mlir::OwningOpRef<mlir::ModuleOp>
moveToContext(mlir::MLIRContext &context, mlir::ModuleOp moduleOp) {
  std::string bytecode;
  llvm::raw_string_ostream os(bytecode);
  if (mlir::failed(mlir::writeBytecodeToFile(moduleOp, os)))
    return {};
  return mlir::parseSourceString<mlir::ModuleOp>(
      bytecode, mlir::ParserConfig(&context, /*verifyAfterParse=*/false));
}

static mlir::OwningOpRef<mlir::ModuleOp>
combineInputs(mlir::MLIRContext &context,
              llvm::ArrayRef<llvm::StringRef> InputFileNames) {
  mlir::Location unknownLoc = mlir::UnknownLoc::get(&context);
  mlir::OwningOpRef<mlir::ModuleOp> hostModule;
  llvm::SmallVector<mlir::OwningOpRef<mlir::ModuleOp>> deviceModules;
  std::optional<bool> isHIP;
  llvm::StringMap<std::string> containerBodies;

  for (llvm::StringRef fileName : InputFileNames) {
    // The first input has nothing to clash with. The others are parsed on
    // their own and then imported.
    bool isFirst = !hostModule && deviceModules.empty();
    mlir::MLIRContext ownContext(context.getDialectRegistry());
    mlir::OwningOpRef<mlir::ModuleOp> moduleOp =
        mlir::parseSourceFile<mlir::ModuleOp>(
            fileName, mlir::ParserConfig(isFirst ? &context : &ownContext));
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

    bool isDevice = loweringOpts->getCudaIsDevice();
    if (!isDevice && hostModule) {
      mlir::emitError(moduleOp->getLoc(), "expected exactly one host module");
      return {};
    }
    if (isDevice)
      setOffloadAttrs(*moduleOp,
                      ("device_" + llvm::Twine(deviceModules.size())).str(),
                      cir::OffloadKind::Device);
    else
      setOffloadAttrs(*moduleOp, "host", cir::OffloadKind::Host);

    renameClashingRecords(*moduleOp, containerBodies);
    if (!isFirst) {
      moduleOp = moveToContext(context, *moduleOp);
      if (!moduleOp) {
        mlir::emitError(unknownLoc)
            << "failed to import input file '" << fileName << "'";
        return {};
      }
    }

    if (isDevice)
      deviceModules.push_back(std::move(moduleOp));
    else
      hostModule = std::move(moduleOp);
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

static int writeModuleToOutput(mlir::ModuleOp moduleOp,
                               llvm::StringRef outputFileName) {
  // Type aliases are only printed for an operation without a parent.
  assert(!moduleOp->getParentOp() && "expected a top-level module");
  std::string errorMessage;
  std::unique_ptr<llvm::ToolOutputFile> outputFile =
      mlir::openOutputFile(outputFileName, &errorMessage, /*isText=*/true);
  if (!outputFile) {
    mlir::emitError(moduleOp.getLoc(), errorMessage);
    return 1;
  }

  // TODO: Support bytecode output.
  moduleOp->print(outputFile->os());
  outputFile->os() << '\n';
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

// Writes each nested module of the container to its own file. Modules that
// would get the same name, e.g. devices that only differ in their arch, get
// their index among those modules appended.
static int splitInput(llvm::StringRef inputFileName,
                      llvm::StringRef outputPrefix,
                      mlir::MLIRContext &context) {
  mlir::OwningOpRef<mlir::ModuleOp> container =
      mlir::parseSourceFile<mlir::ModuleOp>(inputFileName,
                                            mlir::ParserConfig(&context));
  if (!container) {
    mlir::emitError(mlir::UnknownLoc::get(&context))
        << "failed to parse input file '" << inputFileName << "'";
    return 1;
  }
  if (!(*container)->hasAttr(cir::CIRDialect::getOffloadContainerAttrName())) {
    mlir::emitError(container->getLoc(),
                    "expected input to be an offload container");
    return 1;
  }

  // The container verifier guarantees the host module comes first.
  llvm::SmallVector<std::pair<mlir::ModuleOp, std::string>> outputs;
  llvm::StringMap<unsigned> numUses;
  for (mlir::ModuleOp nestedModule : container->getOps<mlir::ModuleOp>()) {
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
    outputFileName += ".cir";

    nestedModule->remove();
    mlir::OwningOpRef<mlir::ModuleOp> detachedModule(nestedModule);
    restoreModule(*detachedModule);
    if (int errorCode = writeModuleToOutput(*detachedModule, outputFileName))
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

  if (Opts.combine == Opts.split) {
    mlir::emitError(unknownLoc, "expected exactly one of -combine or -split");
    return 1;
  }
  if (InputFileNames.empty()) {
    mlir::emitError(unknownLoc, "no input files");
    return 1;
  }

  if (Opts.split) {
    if (InputFileNames.size() != 1) {
      mlir::emitError(unknownLoc, "split mode expects exactly one input");
      return 1;
    }
    return splitInput(InputFileNames.front(), Opts.o, context);
  }

  mlir::OwningOpRef<mlir::ModuleOp> container =
      combineInputs(context, InputFileNames);
  if (!container)
    return 1;
  if (mlir::failed(mlir::verify(*container))) {
    mlir::emitError(container->getLoc(), "failed to verify combined module");
    return 1;
  }

  return writeModuleToOutput(*container, Opts.o.empty() ? "-" : Opts.o);
}
