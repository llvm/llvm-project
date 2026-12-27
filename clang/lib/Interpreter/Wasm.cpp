//===----------------- Wasm.cpp - Wasm Interpreter --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements interpreter support for code execution in WebAssembly.
//
//===----------------------------------------------------------------------===//

#include "Wasm.h"

#include "clang/Basic/TargetInfo.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/TargetParser/Host.h"
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/TargetParser/Triple.h>

#include <clang/Interpreter/Interpreter.h>

#include <string>

namespace lld {
enum Flavor {
  Invalid,
  Gnu,     // -flavor gnu
  MinGW,   // -flavor gnu MinGW
  WinLink, // -flavor link
  Darwin,  // -flavor darwin
  Wasm,    // -flavor wasm
};

using Driver = bool (*)(llvm::ArrayRef<const char *>, llvm::raw_ostream &,
                        llvm::raw_ostream &, bool, bool);

struct DriverDef {
  Flavor f;
  Driver d;
};

struct Result {
  int retCode;
  bool canRunAgain;
};

Result lldMain(llvm::ArrayRef<const char *> args, llvm::raw_ostream &stdoutOS,
               llvm::raw_ostream &stderrOS, llvm::ArrayRef<DriverDef> drivers);
[[noreturn]] void exitLld(int val);

namespace wasm {
bool link(llvm::ArrayRef<const char *> args, llvm::raw_ostream &stdoutOS,
          llvm::raw_ostream &stderrOS, bool exitEarly, bool disableOutput);
} // namespace wasm
} // namespace lld

#include <dlfcn.h>

namespace clang {

std::unique_ptr<IncrementalExecutorBuilder>
IncrementalExecutorBuilder::createDefault() {
  return std::make_unique<WasmIncrementalExecutorBuilder>();
}

llvm::Error
WasmIncrementalExecutorBuilder::configure(IncrementalCompilerBuilder &CB,
                                          const Options &Opts) {
  if (Opts.IsOutOfProcess)
    return llvm::createStringError("Out-of-process execution is not supported "
                                   "by the WebAssembly executor");
  return llvm::Error::success();
}

llvm::Expected<llvm::Triple>
WasmIncrementalExecutorBuilder::getHostJITTriple() const {
  return llvm::Triple(llvm::sys::getProcessTriple());
}

llvm::Expected<std::unique_ptr<IncrementalExecutor>>
WasmIncrementalExecutorBuilder::createExecutor(
    llvm::orc::ThreadSafeContext &TSC, const clang::TargetInfo &TI) {
  std::string ErrorString;
  const llvm::Target *Target =
      llvm::TargetRegistry::lookupTarget(TI.getTriple(), ErrorString);
  if (!Target)
    return llvm::createStringError("Failed to create Wasm Target: " +
                                   ErrorString);

  // Point the TargetMachine at the LLVMContext's -mllvm library options, as
  // OrcIncrementalExecutorBuilder does for the JIT's.
  llvm::TargetOptions TO;
  TSC.withContextDo([&](llvm::LLVMContext *Ctx) {
    TO.MCOptions.LibraryOptions = &Ctx->getLibraryOptions();
  });
  std::unique_ptr<llvm::TargetMachine> TM(Target->createTargetMachine(
      TI.getTriple(), "", "", TO, llvm::Reloc::Model::PIC_));
  if (!TM)
    return llvm::createStringError("Failed to create Wasm TargetMachine");

  llvm::Error Err = llvm::Error::success();
  std::unique_ptr<IncrementalExecutor> Executor =
      std::make_unique<WasmIncrementalExecutor>(Err, std::move(TM));
  if (Err)
    return std::move(Err);
  return std::move(Executor);
}

WasmIncrementalExecutor::WasmIncrementalExecutor(
    llvm::Error &Err, std::unique_ptr<llvm::TargetMachine> TargetMachine)
    : TM(std::move(TargetMachine)) {
  llvm::ErrorAsOutParameter EAO(&Err);

  if (Err)
    return;

  if (auto EC =
          llvm::sys::fs::createUniqueDirectory("clang-wasm-exec-", TempDir))
    Err = llvm::make_error<llvm::StringError>(
        "Failed to create temporary directory for Wasm executor: " +
            EC.message(),
        llvm::inconvertibleErrorCode());
}

WasmIncrementalExecutor::~WasmIncrementalExecutor() = default;

llvm::Error WasmIncrementalExecutor::addModule(PartialTranslationUnit &PTU) {
  // The TargetMachine reads the options of one LLVMContext, and its
  // LastSubtargetCache must not see functions from another one.
  assert(TM->Options.MCOptions.LibraryOptions ==
             &PTU.TheModule->getContext().getLibraryOptions() &&
         "module is not in the executor's LLVMContext");

  llvm::SmallString<256> ObjectFileName(TempDir);
  llvm::sys::path::append(ObjectFileName, PTU.TheModule->getName() + ".o");

  llvm::SmallString<256> BinaryFileName(TempDir);
  llvm::sys::path::append(BinaryFileName, PTU.TheModule->getName() + ".wasm");

  std::error_code EC;
  llvm::raw_fd_ostream ObjectFileOutput(ObjectFileName, EC);

  if (EC)
    return llvm::errorCodeToError(EC);

  llvm::legacy::PassManager PM;
  if (TM->addPassesToEmitFile(PM, ObjectFileOutput, nullptr,
                              llvm::CodeGenFileType::ObjectFile)) {
    return llvm::make_error<llvm::StringError>(
        "Wasm backend cannot produce object.", llvm::inconvertibleErrorCode());
  }

  if (!PM.run(*PTU.TheModule)) {

    return llvm::make_error<llvm::StringError>("Failed to emit Wasm object.",
                                               llvm::inconvertibleErrorCode());
  }

  ObjectFileOutput.close();

  std::string Emulation = "-m";
  Emulation +=
      llvm::Triple(PTU.TheModule->getTargetTriple()).getArchName().str();
  std::vector<const char *> LinkerArgs = {"wasm-ld",
                                          Emulation.c_str(),
                                          "-shared",
                                          "--import-memory",
                                          "--stack-first",
                                          "--allow-undefined",
                                          ObjectFileName.c_str(),
                                          "-o",
                                          BinaryFileName.c_str()};

  const lld::DriverDef WasmDriver = {lld::Flavor::Wasm, &lld::wasm::link};
  std::vector<lld::DriverDef> WasmDriverArgs;
  WasmDriverArgs.push_back(WasmDriver);
  lld::Result Result =
      lld::lldMain(LinkerArgs, llvm::outs(), llvm::errs(), WasmDriverArgs);

  // A fatal error may have recovered control flow without restoring LLD's
  // process state. Do not allow another incremental link in that case.
  if (!Result.canRunAgain)
    lld::exitLld(Result.retCode);

  if (Result.retCode)
    return llvm::make_error<llvm::StringError>(
        "Failed to link incremental module", llvm::inconvertibleErrorCode());

  void *LoadedLibModule =
      dlopen(BinaryFileName.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (LoadedLibModule == nullptr) {
    llvm::errs() << dlerror() << '\n';
    return llvm::make_error<llvm::StringError>(
        "Failed to load incremental module", llvm::inconvertibleErrorCode());
  }

  return llvm::Error::success();
}

llvm::Error WasmIncrementalExecutor::removeModule(PartialTranslationUnit &PTU) {
  return llvm::make_error<llvm::StringError>("Not implemented yet",
                                             llvm::inconvertibleErrorCode());
}

llvm::Error WasmIncrementalExecutor::runCtors() const {
  // This seems to be automatically done when using dlopen()
  return llvm::Error::success();
}

llvm::Error WasmIncrementalExecutor::cleanUp() {
  // Can't call cleanUp through IncrementalExecutor as it
  // tries to deinitialize JIT which hasn't been initialized
  return llvm::Error::success();
}

llvm::Expected<llvm::orc::ExecutorAddr>
WasmIncrementalExecutor::getSymbolAddress(llvm::StringRef Name,
                                          SymbolNameKind NameKind) const {
  void *Sym = dlsym(RTLD_DEFAULT, Name.str().c_str());
  if (!Sym) {
    return llvm::make_error<llvm::StringError>("dlsym failed for symbol: " +
                                                   Name.str(),
                                               llvm::inconvertibleErrorCode());
  }

  return llvm::orc::ExecutorAddr::fromPtr(Sym);
}

llvm::Error WasmIncrementalExecutor::LoadDynamicLibrary(const char *name) {
  void *handle = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
  if (!handle) {
    llvm::errs() << dlerror() << '\n';
    return llvm::make_error<llvm::StringError>("Failed to load dynamic library",
                                               llvm::inconvertibleErrorCode());
  }
  return llvm::Error::success();
}
} // namespace clang
