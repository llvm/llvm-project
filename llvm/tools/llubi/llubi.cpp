//===------------- llubi.cpp - LLVM UB-aware Interpreter --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This utility provides an UB-aware interpreter for programs in LLVM bitcode.
// It is not built on top of the existing ExecutionEngine interface, but instead
// implements its own value representation, state tracking and interpreter loop.
//
//===----------------------------------------------------------------------===//

#include "AnalysisVerifier.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/UBAwareInterpreter/Context.h"

using namespace llvm;

static cl::opt<std::string> InputFile(cl::desc("<input bitcode>"),
                                      cl::Positional, cl::init("-"));

static cl::list<std::string> InputArgv(cl::ConsumeAfter,
                                       cl::desc("<program arguments>..."));

static cl::opt<std::string>
    EntryFunc("entry-function",
              cl::desc("Specify the entry function (default = 'main') "
                       "of the executable"),
              cl::value_desc("function"), cl::init("main"));

static cl::opt<std::string>
    FakeArgv0("fake-argv0",
              cl::desc("Override the 'argv[0]' value passed into the executing"
                       " program"),
              cl::value_desc("executable"));

static cl::opt<bool>
    Verbose("verbose", cl::desc("Print results for each instruction executed."),
            cl::init(false));

cl::OptionCategory InterpreterCategory("Interpreter Options");

static cl::opt<unsigned> MaxMem(
    "max-mem",
    cl::desc("Max amount of memory (in bytes) that can be allocated by the"
             " program, including stack, heap, and global variables."),
    cl::value_desc("N"), cl::init(std::numeric_limits<unsigned>::max()),
    cl::cat(InterpreterCategory));

static cl::opt<unsigned>
    MaxSteps("max-steps",
             cl::desc("Max number of instructions executed."
                      " Set to 0 to disable the limit."),
             cl::value_desc("N"), cl::init(0), cl::cat(InterpreterCategory));

static cl::opt<unsigned> MaxStackDepth(
    "max-stack-depth",
    cl::desc("Max stack depth (default = 256). Set to 0 to disable the limit."),
    cl::value_desc("N"), cl::init(256), cl::cat(InterpreterCategory));

static cl::opt<unsigned>
    VScale("vscale", cl::desc("The value of llvm.vscale (default = 4)"),
           cl::value_desc("N"), cl::init(4), cl::cat(InterpreterCategory));

static cl::opt<unsigned>
    Seed("seed",
         cl::desc("Random seed for non-deterministic behavior (default = 0)"),
         cl::value_desc("N"), cl::init(0), cl::cat(InterpreterCategory));

static cl::opt<bool>
    Deterministic("deterministic",
                  cl::desc("Disable interpreter-introduced non-determinism."),
                  cl::init(false), cl::cat(InterpreterCategory));

static cl::opt<bool> FuseFMulAdd("fuse-fmuladd",
                                 cl::desc("Fuse llvm.fmuladd.* intrinsic"),
                                 cl::init(true), cl::cat(InterpreterCategory));

enum class VerifyAnalysisKind {
  KnownBits,
  All,
};

static cl::list<VerifyAnalysisKind> VerifyAnalyses(
    "verify-analysis", cl::CommaSeparated,
    cl::desc("Verify static analysis results against runtime values:"),
    cl::values(clEnumValN(VerifyAnalysisKind::KnownBits, "knownbits",
                          "Verify ValueTracking computeKnownBits() results."),
               clEnumValN(VerifyAnalysisKind::All, "all",
                          "Enable all available analysis verifiers.")),
    cl::cat(InterpreterCategory));

static cl::opt<bool> NoVerify("disable-verify",
                              cl::desc("Do not run the IR verifier"),
                              cl::init(false), cl::cat(InterpreterCategory));

cl::opt<ubi::UndefValueBehavior> UndefBehavior(
    "undef-behavior", cl::desc("Choose undef value behavior:"),
    cl::values(clEnumValN(ubi::UndefValueBehavior::NonDeterministic, "nondet",
                          "Each load of an uninitialized byte yields a freshly "
                          "random value."),
               clEnumValN(ubi::UndefValueBehavior::Zero, "zero",
                          "All uses of an uninitialized byte yield zero.")));

cl::opt<ubi::NaNPropagationBehavior> NaNPropagationBehavior(
    "nan-behavior", cl::desc("Choose NaN propagation behavior:"),
    cl::values(
        clEnumValN(ubi::NaNPropagationBehavior::NonDeterministic, "nondet",
                   "Non-deterministically choose from valid NaN results as "
                   "specified by language reference."),
        clEnumValN(ubi::NaNPropagationBehavior::PreferredNaN, "preferred",
                   "The quiet bit is set and the payload is all-zero."),
        clEnumValN(
            ubi::NaNPropagationBehavior::QuietingNaN, "quieting",
            "The quiet bit is set and the payload is copied from any input"
            "operand that is a NaN."),
        clEnumValN(ubi::NaNPropagationBehavior::UnchangedNaN, "unchanged",
                   "The quiet bit and payload are copied from any input operand"
                   "that is a NaN"),
        clEnumValN(ubi::NaNPropagationBehavior::TargetSpecificNaN,
                   "target-specific",
                   "The quiet bit is set and the payload is picked from a "
                   "known target-specific set of \"extra\" possible NaN "
                   "payloads.")),
    cl::init(ubi::NaNPropagationBehavior::NonDeterministic));

class NoopEventHandler : public ubi::EventHandler {
protected:
  ubi::AnalysisVerifier *Verifier = nullptr;

public:
  explicit NoopEventHandler(ubi::AnalysisVerifier *Verifier = nullptr)
      : Verifier(Verifier) {}

  void onImmediateUB(StringRef Msg) override {
    errs() << "Immediate UB detected: " << Msg << '\n';
  }

  void onError(StringRef Msg) override { errs() << "Error: " << Msg << '\n'; }

  void onUnrecognizedInstruction(Instruction &I) override {
    errs() << "Unrecognized instruction: " << I << '\n';
  }

  bool onFunctionEntry(Function &F, ArrayRef<ubi::AnyValue> Args,
                       CallBase *CallSite, ubi::ExecutorBase &Exec) override {
    if (Verifier)
      Verifier->onFunctionEntry(F, Args, CallSite);
    return true;
  }

  bool onInstructionExecuted(Instruction &I,
                             const ubi::AnyValue &Result) override {
    if (Verifier)
      Verifier->onInstructionExecuted(I, Result);
    return true;
  }

  bool onFunctionExit(Function &F, const ubi::AnyValue &RetVal,
                      ubi::ExecutorBase &Exec) override {
    if (Verifier)
      Verifier->onFunctionExit(F, RetVal);
    return true;
  }

  void onProgramExit(const ubi::ProgramExitInfo &Info) override {
    if (Verifier)
      Verifier->onProgramExit(Info);
  }
};

class VerboseEventHandler : public NoopEventHandler {
  ubi::AnyValuePrinter OS;

public:
  VerboseEventHandler(ubi::Context &Ctx,
                      ubi::AnalysisVerifier *Verifier = nullptr)
      : NoopEventHandler(Verifier), OS(Ctx, errs()) {}

  bool onInstructionExecuted(Instruction &I,
                             const ubi::AnyValue &Result) override {
    if (Result.isNone()) {
      OS << I << '\n';
    } else {
      OS << I << " => " << Result << '\n';
    }

    return NoopEventHandler::onInstructionExecuted(I, Result);
  }

  bool onBBJump(Instruction &I, BasicBlock &To) override {
    OS << I << " jump to ";
    To.printAsOperand(OS, /*PrintType=*/false);
    OS << '\n';
    return true;
  }

  bool onFunctionEntry(Function &F, ArrayRef<ubi::AnyValue> Args,
                       CallBase *CallSite, ubi::ExecutorBase &Exec) override {
    OS << "Entering function: " << F.getName() << '\n';
    size_t ArgSize = F.arg_size();
    for (auto &&[Idx, Arg] : enumerate(Args)) {
      if (Idx >= ArgSize)
        OS << "  vaarg[" << (Idx - ArgSize) << "] = " << Arg << '\n';
      else
        OS << "  " << *F.getArg(Idx) << " = " << Arg << '\n';
    }
    return NoopEventHandler::onFunctionEntry(F, Args, CallSite, Exec);
  }

  bool onFunctionExit(Function &F, const ubi::AnyValue &RetVal,
                      ubi::ExecutorBase &Exec) override {
    OS << "Exiting function: " << F.getName() << '\n';
    return NoopEventHandler::onFunctionExit(F, RetVal, Exec);
  }

  void onProgramExit(const ubi::ProgramExitInfo &Info) override {
    NoopEventHandler::onProgramExit(Info);
    switch (Info.Kind) {
    case ubi::ProgramExitInfo::ProgramExitKind::Returned:
      return;
    case ubi::ProgramExitInfo::ProgramExitKind::Failed:
      return;
    case ubi::ProgramExitInfo::ProgramExitKind::Exited:
      OS << "Program exited with code " << Info.ExitCode << '\n';
      return;
    case ubi::ProgramExitInfo::ProgramExitKind::Aborted:
      OS << "Program aborted.\n";
      return;
    case ubi::ProgramExitInfo::ProgramExitKind::Terminated:
      OS << "Program terminated.\n";
      return;
    }

    llvm_unreachable("Unknown ProgramExitKind");
  }
};

int main(int argc, char **argv) {
  InitLLVM X(argc, argv);

  cl::LibraryOptionsContext Options;
  cl::parseCommandLineOptions(Options, ArrayRef(argv, argc),
                              "llvm ub-aware interpreter\n");
  LLVMContext Context(&Options);

  if (EntryFunc.empty()) {
    WithColor::error() << "--entry-function name cannot be empty\n";
    return 1;
  }

  if (VScale == 0) {
    WithColor::error() << "--vscale value must be positive\n";
    return 1;
  }

  if (!isPowerOf2_32(VScale)) {
    WithColor::error() << "--vscale value must be a power of 2\n";
    return 1;
  }

  // Load the bitcode...
  SMDiagnostic Err;
  AsmParserContext ParserContext;
  std::unique_ptr<Module> Owner =
      parseIRFile(InputFile, Err, Context, /*Callbacks=*/{}, &ParserContext);
  Module *Mod = Owner.get();
  if (!Mod) {
    Err.print(argv[0], errs());
    return 1;
  }

  if (!NoVerify && verifyModule(*Mod, &errs())) {
    WithColor::error() << InputFile << ": input module is broken!\n";
    return 1;
  }

  // If the user specifically requested an argv[0] to pass into the program,
  // do it now.
  if (!FakeArgv0.empty()) {
    InputFile = static_cast<std::string>(FakeArgv0);
  } else {
    // Otherwise, if there is a .bc suffix on the executable strip it off, it
    // might confuse the program.
    if (StringRef(InputFile).ends_with(".bc"))
      InputFile.erase(InputFile.length() - 3);
  }

  // Add the module's name to the start of the vector of arguments to main().
  InputArgv.insert(InputArgv.begin(), InputFile);

  // Initialize the execution context and set parameters.
  ubi::Context Ctx(*Mod, &ParserContext);
  Ctx.setMemoryLimit(MaxMem);
  Ctx.setVScale(VScale);
  Ctx.setMaxSteps(MaxSteps);
  Ctx.setMaxStackDepth(MaxStackDepth);
  Ctx.setFusedMultiplyAdd(FuseFMulAdd);
  Ctx.setDeterministic(Deterministic);
  Ctx.setUndefValueBehavior(UndefBehavior);
  Ctx.setNaNPropagationBehavior(NaNPropagationBehavior);
  Ctx.reseed(Seed);

  if (!Ctx.initGlobalValues()) {
    WithColor::error() << "Failed to initialize global values (e.g., the "
                          "memory limit may be too low).\n";
    return 1;
  }

  // Call the main function from M as if its signature were:
  //   int main (int argc, char **argv)
  // using the contents of Args to determine argc & argv
  Function *EntryFn = Mod->getFunction(EntryFunc);
  if (!EntryFn) {
    WithColor::error() << '\'' << EntryFunc
                       << "\' function not found in module.\n";
    return 1;
  }
  if (EntryFn->isDeclaration()) {
    WithColor::error() << '\'' << EntryFunc << "\' must be definition.\n";
    return 1;
  }
  TargetLibraryInfo TLI(Ctx.getTLIImpl());
  Type *IntTy = IntegerType::get(Ctx.getContext(), TLI.getIntSize());
  Type *PtrTy = PointerType::getUnqual(Ctx.getContext());
  auto *MainFuncTy = FunctionType::get(IntTy, {IntTy, PtrTy}, false);
  SmallVector<ubi::AnyValue> Args;
  if (EntryFn->getFunctionType() == MainFuncTy) {
    const ubi::AnyValue *Argc =
        Ctx.getConstantValue(ConstantInt::get(IntTy, InputArgv.size()));
    assert(Argc && "failed to initialize argc");
    Args.push_back(*Argc);

    uint32_t PtrSize = Ctx.getDataLayout().getPointerSize();
    uint64_t PtrsSize = PtrSize * (InputArgv.size() + 1);
    auto ArgvPtrsMem = Ctx.allocate(PtrsSize, 8, "argv",
                                    /*AS=*/0, ubi::MemInitKind::Zeroed,
                                    ubi::MemAllocKind::Global);
    if (!ArgvPtrsMem) {
      WithColor::error() << "Failed to allocate memory for argv pointers.\n";
      return 1;
    }
    for (const auto &[Idx, Arg] : enumerate(InputArgv)) {
      uint64_t Size = Arg.length() + 1;
      auto ArgvStrMem = Ctx.allocate(Size, 8, "argv_str",
                                     /*AS=*/0, ubi::MemInitKind::Zeroed,
                                     ubi::MemAllocKind::Global);
      if (!ArgvStrMem) {
        WithColor::error() << "Failed to allocate memory for argv strings.\n";
        return 1;
      }
      ubi::Pointer ArgPtr = Ctx.deriveFromMemoryObject(ArgvStrMem);
      Ctx.storeRawBytes(*ArgvStrMem, 0, Arg.c_str(), Arg.length());
      Ctx.store(*ArgvPtrsMem, Idx * PtrSize, ArgPtr, PtrTy);
    }
    Args.push_back(Ctx.deriveFromMemoryObject(ArgvPtrsMem));
  } else if (!EntryFn->arg_empty()) {
    // If the signature does not match (e.g., llvm-reduce change the signature
    // of main), it will pass null values for all arguments.
    WithColor::warning()
        << "The signature of function '" << EntryFunc
        << "' does not match 'int main(int, char**)', passing null values for "
           "all arguments.\n";
    Args.reserve(EntryFn->arg_size());
    for (Argument &Arg : EntryFn->args())
      Args.push_back(ubi::AnyValue::getNullValue(Ctx, Arg.getType()));
  }

  std::optional<ubi::AnalysisVerifier> Verifier;
  if (!VerifyAnalyses.empty()) {
    Verifier.emplace(Ctx);
    if (is_contained(VerifyAnalyses, VerifyAnalysisKind::All) ||
        is_contained(VerifyAnalyses, VerifyAnalysisKind::KnownBits))
      Verifier->addCheck(ubi::createKnownBitsCheck());
  }

  ubi::AnalysisVerifier *VerifierPtr = Verifier ? &*Verifier : nullptr;
  NoopEventHandler NoopHandler(VerifierPtr);
  VerboseEventHandler VerboseHandler(Ctx, VerifierPtr);
  ubi::EventHandler &ActiveHandler = Verbose ? VerboseHandler : NoopHandler;

  ubi::AnyValue RetVal;
  ubi::ProgramExitInfo ExitInfo =
      Ctx.runFunction(*EntryFn, Args, RetVal, ActiveHandler);
  if (Verifier && Verifier->hasViolations()) {
    Verifier->printViolations(errs());
    WithColor::error() << "Analysis verification failed.\n";
    return 1;
  }
  switch (ExitInfo.Kind) {
  case ubi::ProgramExitInfo::ProgramExitKind::Failed:
    WithColor::error() << "Execution of function '" << EntryFunc
                       << "' failed.\n";
    return 1;
  case ubi::ProgramExitInfo::ProgramExitKind::Aborted:
  case ubi::ProgramExitInfo::ProgramExitKind::Terminated:
    return 134;
  case ubi::ProgramExitInfo::ProgramExitKind::Exited:
    return static_cast<int>(ExitInfo.ExitCode & 0xFF);
  case ubi::ProgramExitInfo::ProgramExitKind::Returned:
    // If the function returns an integer, return that as the exit code.
    if (EntryFn->getReturnType()->isIntegerTy()) {
      assert(!RetVal.isNone() && "Expected a return value from entry function");
      if (RetVal.isPoison()) {
        WithColor::error() << "Execution of function '" << EntryFunc
                           << "' resulted in poison return value.\n";
        return 1;
      }
      APInt Result = RetVal.asInteger();
      return (int)Result.extractBitsAsZExtValue(
          std::min(Result.getBitWidth(), 8U), 0);
    }
    return 0;
  }

  llvm_unreachable("Unknown ProgramExitKind");
}
