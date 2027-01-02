//===--- tools/clang-repl/ClangRepl.cpp - clang-repl - the Clang REPL -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file implements a REPL tool on top of clang.
//
//===----------------------------------------------------------------------===//

#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/DiagnosticFrontend.h"
#include "clang/Basic/Version.h"
#include "clang/Config/config.h"
#include "clang/Driver/Compilation.h"
#include "clang/Driver/Driver.h"
#include "clang/Driver/RocmInstallationDetector.h"
#include "clang/Driver/ToolChain.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Interpreter/CodeCompletion.h"
#include "clang/Interpreter/Interpreter.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/LineEditor/LineEditor.h"
#include "llvm/Option/OptionsStruct.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ManagedStatic.h" // llvm_shutdown
#include "llvm/Support/Path.h"
#include "llvm/Support/Signals.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include <optional>

#include <string>
#include <vector>

// Disable LSan for this test.
// FIXME: Re-enable once we can assume GCC 13.2 or higher.
// https://llvm.org/github.com/llvm/llvm-project/issues/67586.
#if LLVM_ADDRESS_SANITIZER_BUILD || LLVM_HWADDRESS_SANITIZER_BUILD
#include <sanitizer/lsan_interface.h>
LLVM_ATTRIBUTE_USED int __lsan_is_turned_off() { return 1; }
#endif

#define DEBUG_TYPE "clang-repl"

#define OPTIONS_STRUCT_DECL
#define OPTIONS_STRUCT_DEFS
#include "Opts.inc"

static std::string OOPExecutor;

static llvm::Error sanitizeOopArguments(const ClangReplOptions &Opts,
                                        const char *ArgV0) {
  bool HasOOPExecutor = Opts.oop_executor.has_value();
  bool HasOOPExecutorConnect = !Opts.oop_executor_connect.empty();
  // Only one of -oop-executor and -oop-executor-connect can be used.
  if (HasOOPExecutor && HasOOPExecutorConnect)
    return llvm::make_error<llvm::StringError>(
        "Only one of -oop-executor and -oop-executor-connect can be specified",
        llvm::inconvertibleErrorCode());

  llvm::Triple SystemTriple(llvm::sys::getProcessTriple());
  // TODO: Remove once out-of-process execution support is implemented for
  // non-Unix platforms.
  if ((!SystemTriple.isOSBinFormatELF() &&
       !SystemTriple.isOSBinFormatMachO()) &&
      (HasOOPExecutor || HasOOPExecutorConnect))
    return llvm::make_error<llvm::StringError>(
        SystemTriple.isOSEmscripten()
            ? "Out-of-process execution is not supported by the WebAssembly "
              "executor"
            : "Out-of-process execution is only supported on Unix platforms",
        llvm::inconvertibleErrorCode());

  // If -slab-allocate is passed, check that we're not trying to use it in
  // -oop-executor or -oop-executor-connect mode.
  //
  // FIXME: Remove once we enable remote slab allocation.
  if (!Opts.slab_allocate.empty()) {
    if (HasOOPExecutor || HasOOPExecutorConnect)
      return llvm::make_error<llvm::StringError>(
          "-slab-allocate cannot be used with -oop-executor or "
          "-oop-executor-connect",
          llvm::inconvertibleErrorCode());
  }

  // Out-of-process executors require the ORC runtime. ORC Runtime Path
  // resolution is done in Interpreter.cpp.

  // If -oop-executor was used but no value was specified then use a sensible
  // default.
  if (HasOOPExecutor && OOPExecutor.empty()) {
    llvm::SmallString<256> OOPExecutorPath(llvm::sys::fs::getMainExecutable(
        ArgV0, reinterpret_cast<void *>(&sanitizeOopArguments)));
    llvm::sys::path::remove_filename(OOPExecutorPath);
    llvm::sys::path::append(OOPExecutorPath, "llvm-jitlink-executor");
    OOPExecutor = OOPExecutorPath.str().str();
  }

  return llvm::Error::success();
}

static llvm::Expected<unsigned> getSlabAllocSize(llvm::StringRef SizeString) {
  SizeString = SizeString.trim();

  uint64_t Units = 1024;

  if (SizeString.ends_with_insensitive("kb"))
    SizeString = SizeString.drop_back(2).rtrim();
  else if (SizeString.ends_with_insensitive("mb")) {
    Units = 1024 * 1024;
    SizeString = SizeString.drop_back(2).rtrim();
  } else if (SizeString.ends_with_insensitive("gb")) {
    Units = 1024 * 1024 * 1024;
    SizeString = SizeString.drop_back(2).rtrim();
  } else if (SizeString.empty())
    return 0;

  uint64_t SlabSize = 0;
  if (SizeString.getAsInteger(10, SlabSize))
    return llvm::make_error<llvm::StringError>(
        "Invalid numeric format for slab size", llvm::inconvertibleErrorCode());

  return SlabSize * Units;
}

static void LLVMErrorHandler(void *UserData, const char *Message,
                             bool GenCrashDiag) {
  auto &Diags = *static_cast<clang::DiagnosticsEngine *>(UserData);

  Diags.Report(clang::diag::err_fe_error_backend) << Message;

  // Run the interrupt handlers to make sure any special cleanups get done, in
  // particular that we remove files registered with RemoveFileOnSignal.
  llvm::sys::RunInterruptHandlers();

  // We cannot recover from llvm errors.  When reporting a fatal error, exit
  // with status 70 to generate crash diagnostics.  For BSD systems this is
  // defined as an internal software error. Otherwise, exit with status 1.

  exit(GenCrashDiag ? 70 : 1);
}

// If we are running with -verify a reported has to be returned as unsuccess.
// This is relevant especially for the test suite.
static int checkDiagErrors(const clang::CompilerInstance *CI, bool HasError) {
  unsigned Errs = CI->getDiagnostics().getClient()->getNumErrors();
  if (CI->getDiagnosticOpts().VerifyDiagnostics) {
    // If there was an error that came from the verifier we must return 1 as
    // an exit code for the process. This will make the test fail as expected.
    clang::DiagnosticConsumer *Client = CI->getDiagnostics().getClient();
    Client->EndSourceFile();
    Errs = Client->getNumErrors();

    // The interpreter expects BeginSourceFile/EndSourceFiles to be balanced.
    Client->BeginSourceFile(CI->getLangOpts(), &CI->getPreprocessor());
  }
  return (Errs || HasError) ? EXIT_FAILURE : EXIT_SUCCESS;
}

struct ReplListCompleter {
  clang::IncrementalCompilerBuilder &CB;
  clang::Interpreter &MainInterp;
  ReplListCompleter(clang::IncrementalCompilerBuilder &CB,
                    clang::Interpreter &Interp)
      : CB(CB), MainInterp(Interp) {};

  std::vector<llvm::LineEditor::Completion> operator()(llvm::StringRef Buffer,
                                                       size_t Pos) const;
  std::vector<llvm::LineEditor::Completion>
  operator()(llvm::StringRef Buffer, size_t Pos, llvm::Error &ErrRes) const;
};

std::vector<llvm::LineEditor::Completion>
ReplListCompleter::operator()(llvm::StringRef Buffer, size_t Pos) const {
  auto Err = llvm::Error::success();
  auto res = (*this)(Buffer, Pos, Err);
  if (Err)
    llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(), "error: ");
  return res;
}

std::vector<llvm::LineEditor::Completion>
ReplListCompleter::operator()(llvm::StringRef Buffer, size_t Pos,
                              llvm::Error &ErrRes) const {
  std::vector<llvm::LineEditor::Completion> Comps;
  std::vector<std::string> Results;

  auto CI = CB.CreateCpp();
  if (auto Err = CI.takeError()) {
    ErrRes = std::move(Err);
    return {};
  }

  size_t Lines =
      std::count(Buffer.begin(), std::next(Buffer.begin(), Pos), '\n') + 1;
  auto Interp = clang::Interpreter::create(std::move(*CI));

  if (auto Err = Interp.takeError()) {
    // log the error and returns an empty vector;
    ErrRes = std::move(Err);

    return {};
  }
  auto *MainCI = (*Interp)->getCompilerInstance();
  auto CC = clang::ReplCodeCompleter();
  CC.codeComplete(MainCI, Buffer, Lines, Pos + 1,
                  MainInterp.getCompilerInstance(), Results);
  for (auto c : Results) {
    if (c.find(CC.Prefix) == 0)
      Comps.push_back(
          llvm::LineEditor::Completion(c.substr(CC.Prefix.size()), c));
  }
  return Comps;
}

llvm::ExitOnError ExitOnErr;
int main(int argc, const char **argv) {
  llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);

  ExitOnErr.setBanner("clang-repl: ");
  llvm::llvm_shutdown_obj Y; // Call llvm_shutdown() on exit.

  // Initialize all targets (required for device offloading)
  llvm::InitializeAllTargetInfos();
  llvm::InitializeAllTargets();
  llvm::InitializeAllTargetMCs();
  llvm::InitializeAllAsmPrinters();
  llvm::InitializeAllAsmParsers();

  llvm::BumpPtrAllocator Alloc;
  llvm::StringSaver Saver(Alloc);
  ClangReplOptions Opts;
  llvm::SmallVector<llvm::StringRef> OptInputs;
  ExitOnErr(llvm::opt::parseToolArgs(Opts, argc, argv, Alloc, OptInputs));
  if (Opts.help || Opts.help_hidden) {
    ClangReplOptions::optTable().printHelp(llvm::outs(),
                                           "clang-repl [options] [code to run]",
                                           "Clang REPL", Opts.help_hidden);
    return 0;
  }

  std::vector<const char *> ClangArgv;
  for (llvm::StringRef Arg : Opts.Xcc)
    ClangArgv.push_back(Saver.save(Arg).data());
  for (llvm::StringRef Arg : Opts.mllvm) {
    ClangArgv.push_back("-mllvm");
    ClangArgv.push_back(Saver.save(Arg).data());
  }

  auto IEB = clang::IncrementalExecutorBuilder::createDefault();
  if (Opts.host_supports_jit) {
    llvm::outs() << (IEB->supportsJIT() ? "true\n" : "false\n");
    return 0;
  } else if (Opts.host_jit_triple) {
    auto T = ExitOnErr(IEB->getHostJITTriple());
    llvm::outs() << T.normalize() << '\n';
    return 0;
  }

  OOPExecutor = Opts.oop_executor.value_or("").str();
  ExitOnErr(sanitizeOopArguments(Opts, argv[0]));

  clang::IncrementalCompilerBuilder CB;
  CB.SetCompilerArgs(ClangArgv);

  auto SizeOrErr = getSlabAllocSize(Opts.slab_allocate);
  if (!SizeOrErr) {
    llvm::logAllUnhandledErrors(SizeOrErr.takeError(), llvm::errs(), "error: ");
    return EXIT_FAILURE;
  }

  clang::IncrementalExecutorBuilder::Options ExecutorOpts;
  ExecutorOpts.IsOutOfProcess =
      !OOPExecutor.empty() || !Opts.oop_executor_connect.empty();
  ExecutorOpts.ExecutorPath = OOPExecutor;
  ExecutorOpts.ExecutorConnect = Opts.oop_executor_connect.str();
  ExecutorOpts.RuntimePath = Opts.orc_runtime.str();
  ExecutorOpts.SlabAllocateSize = *SizeOrErr;
  ExecutorOpts.UseSharedMemory = Opts.use_shared_memory;
  ExitOnErr(IEB->configure(CB, ExecutorOpts));

  // FIXME: Support both CUDA and HIP setups at the same time, for example with
  // one interpreter per device language in a multi-interpreter setup.
  bool UseHip = Opts.device == clang::OffloadType::HIP;
  bool DeviceEnabled = Opts.device.has_value();

  clang::OffloadType OffloadKind =
      UseHip ? clang::OffloadType::HIP : clang::OffloadType::CUDA;
  std::string DevicePath = (UseHip ? Opts.rocm_path : Opts.cuda_path).str();
  llvm::StringRef DeviceOffloadArch = !Opts.offload_arch.empty()
                                          ? Opts.offload_arch
                                          : (UseHip ? "native" : "sm_35");

  std::unique_ptr<clang::CompilerInstance> DeviceCI;

  // Use the HIP runtime from the ROCm installation that the driver selected
  // for the HIP compilation.
  std::string HIPRuntimePath;
  if (UseHip)
    CB.SetDriverCompilationCallback(
        [&HIPRuntimePath](const clang::driver::Compilation &C) -> llvm::Error {
          if (!C.hasOffloadToolChain<clang::driver::Action::OFK_HIP>())
            return llvm::Error::success();
          clang::driver::RocmInstallationDetector Rocm(
              C.getDriver(), C.getDefaultToolChain().getTriple(), C.getArgs());
          if (!Rocm.hasHIPRuntime())
            return llvm::Error::success();
          llvm::SmallString<256> Path(Rocm.getLibPath());
          llvm::sys::path::append(Path, "libamdhip64.so");
          if (C.getDriver().getVFS().exists(Path))
            HIPRuntimePath = std::string(Path);
          return llvm::Error::success();
        });

  if (DeviceEnabled) {
    CB.SetDeviceSDK(DevicePath);
    CB.SetOffloadArch(DeviceOffloadArch);
    DeviceCI = ExitOnErr(CB.CreateDevice(OffloadKind));
  }

  // The driver arguments of the host, for '#pragma clang repl optimize'.
  std::vector<std::string> DriverArgs;
  CB.SetDriverCompilationCallback([&](const clang::driver::Compilation &C) {
    DriverArgs = clang::IncrementalCompilerBuilder::getDriverArgs(C);
    return llvm::Error::success();
  });

  // FIXME: Investigate if we could use runToolOnCodeWithArgs from tooling. It
  // can replace the boilerplate code for creation of the compiler instance.
  std::unique_ptr<clang::CompilerInstance> CI;
  if (DeviceEnabled) {
    CI = ExitOnErr(CB.CreateHost(OffloadKind));
  } else {
    CI = ExitOnErr(CB.CreateCpp());
  }

  // Set an error handler, so that any LLVM backend diagnostics go through our
  // error handler.
  llvm::install_fatal_error_handler(LLVMErrorHandler,
                                    static_cast<void *>(&CI->getDiagnostics()));

  // Load any requested plugins.
  CI->LoadRequestedPlugins();
  if (DeviceEnabled)
    DeviceCI->LoadRequestedPlugins();

  std::unique_ptr<clang::Interpreter> Interp;

  if (DeviceEnabled) {
    Interp = ExitOnErr(clang::Interpreter::createWithDevice(
        std::move(CI), std::move(DeviceCI), OffloadKind));

    const char *RuntimeLib = UseHip ? "libamdhip64.so" : "libcudart.so";
    std::string RuntimeLibPath = RuntimeLib;
    if (UseHip && !HIPRuntimePath.empty())
      RuntimeLibPath = HIPRuntimePath;
    else if (!DevicePath.empty())
      RuntimeLibPath = DevicePath + "/lib/" + RuntimeLib;
    ExitOnErr(Interp->LoadDynamicLibrary(RuntimeLibPath.c_str()));
  } else {
    Interp =
        ExitOnErr(clang::Interpreter::create(std::move(CI), std::move(IEB)));
  }
  Interp->setDriverArgs(std::move(DriverArgs));

  bool HasError = false;

  for (llvm::StringRef input : OptInputs) {
    if (auto Err = Interp->ParseAndExecute(input)) {
      llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(), "error: ");
      HasError = true;
    }
  }

  if (OptInputs.empty()) {
    llvm::LineEditor LE("clang-repl", Opts.history_file);
    std::string Input;
    LE.setListCompleter(ReplListCompleter(CB, *Interp));
    while (std::optional<std::string> Line = LE.readLine()) {
      llvm::StringRef L = *Line;
      L = L.trim();
      if (L.ends_with("\\")) {
        Input += L.drop_back(1);
        // If it is a preprocessor directive, new lines matter.
        if (L.starts_with('#'))
          Input += "\n";
        LE.setPrompt("clang-repl...   ");
        continue;
      }

      Input += L;
      // If we add more % commands, there should be better architecture than
      // this.
      if (Input == R"(%quit)") {
        break;
      }
      if (Input == R"(%undo)") {
        if (auto Err = Interp->Undo())
          llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(), "error: ");
      } else if (Input == R"(%help)") {
        llvm::outs() << "%help\t\tlist clang-repl %commands\n"
                     << "%undo\t\tundo the previous input\n"
                     << "%lib\t<path>\tlink a dynamic library\n"
                     << "%quit\t\texit clang-repl\n";
      } else if (Input == R"(%lib)") {
        auto Err = llvm::make_error<llvm::StringError>(
            "%lib expects 1 argument: the path to a dynamic library\n",
            std::error_code());
        llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(), "error: ");
      } else if (Input.rfind("%lib ", 0) == 0) {
        if (auto Err = Interp->LoadDynamicLibrary(Input.data() + 5))
          llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(), "error: ");
      } else if (Input[0] == '%') {
        auto Err = llvm::make_error<llvm::StringError>(
            llvm::formatv(
                "Invalid % command \"{0}\", use \"%help\" to list commands\n",
                Input),
            std::error_code());
        llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(), "error: ");
      } else if (auto Err = Interp->ParseAndExecute(Input)) {
        llvm::logAllUnhandledErrors(std::move(Err), llvm::errs(), "error: ");
      }

      Input = "";
      LE.setPrompt("clang-repl> ");
    }
  }

  // Our error handler depends on the Diagnostics object, which we're
  // potentially about to delete. Uninstall the handler now so that any
  // later errors use the default handling behavior instead.
  llvm::remove_fatal_error_handler();

  return checkDiagErrors(Interp->getCompilerInstance(), HasError);
}
