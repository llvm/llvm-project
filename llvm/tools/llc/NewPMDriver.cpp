//===- NewPMDriver.cpp - Driver for llc using new PM ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
///
/// This file is just a split of the code that logically belongs in llc.cpp but
/// that includes the new pass manager headers.
///
//===----------------------------------------------------------------------===//

#include "NewPMDriver.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/RuntimeLibcallInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/CodeGen/MIRParser/MIRParser.h"
#include "llvm/CodeGen/MIRPrinter.h"
#include "llvm/CodeGen/MachineFunctionAnalysis.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineVerifier.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/IRPrintingPasses.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/PrintPasses.h"
#include "llvm/IR/StructuralHash.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Target/CGPassBuilderOption.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace llvm;

static cl::opt<RegAllocType, false, RegAllocTypeParser>
    RegAlloc("regalloc-npm",
             cl::desc("Register allocator to use for new pass manager"),
             cl::Hidden, cl::init(RegAllocType::Unset));

static cl::opt<bool>
    DebugPM("debug-pass-manager", cl::Hidden,
            cl::desc("Print pass management debugging information"));

bool LLCDiagnosticHandler::handleDiagnostics(const DiagnosticInfo &DI) {
  DiagnosticHandler::handleDiagnostics(DI);
  if (DI.getKind() == llvm::DK_SrcMgr) {
    const auto &DISM = cast<DiagnosticInfoSrcMgr>(DI);
    const SMDiagnostic &SMD = DISM.getSMDiag();

    SMD.print(nullptr, errs());

    // For testing purposes, we print the LocCookie here.
    if (DISM.isInlineAsmDiag() && DISM.getLocCookie())
      WithColor::note() << "!srcloc = " << DISM.getLocCookie() << "\n";

    return true;
  }

  if (auto *Remark = dyn_cast<DiagnosticInfoOptimizationBase>(&DI))
    if (!Remark->isEnabled())
      return true;

  DiagnosticPrinterRawOStream DP(errs());
  errs() << LLVMContext::getDiagnosticMessagePrefix(DI.getSeverity()) << ": ";
  DI.print(DP);
  errs() << "\n";
  return true;
}

static llvm::ExitOnError ExitOnErr;

bool llvm::hasCanonicalIR(Module &M, TargetMachine &Target,
                          const TargetLibraryInfoImpl &TLII, bool PrintDiff) {
  PassInstrumentationCallbacks PIC;
  std::string Before;
  stable_hash BeforeHash = 0;
  bool Changed = false;
  PIC.registerBeforeNonSkippedPassCallback([&](StringRef, IRUnitRef IR) {
    const Module *M = dyn_cast<Module>(IR);
    if (!M)
      return;
    BeforeHash = StructuralHash(*M, /*DetailedHash=*/true);
    if (PrintDiff) {
      Before.clear();
      raw_string_ostream OS(Before);
      M->print(OS, nullptr);
    }
  });
  PIC.registerAfterPassCallback(
      [&](StringRef, IRUnitRef IR, const PreservedAnalyses &) {
        const Module *M = dyn_cast<Module>(IR);
        if (!M)
          return;

        if (BeforeHash == StructuralHash(*M, /*DetailedHash=*/true))
          return;

        Changed = true;
        if (!PrintDiff)
          return;

        std::string After;
        raw_string_ostream OS(After);
        M->print(OS, nullptr);
        errs() << "Input IR is not Canonical. Instcombine Changes" << ":\n"
               << doSystemDiff(Before, After, "-%l\n", "+%l\n", " %l\n");
      });

  PassBuilder PB(M.getContext(), &Target, std::nullopt, std::nullopt, &PIC);
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;

  FAM.registerPass([&] { return TargetLibraryAnalysis(TLII); });
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  FunctionPassManager FPM;
  FPM.addPass(InstCombinePass());
  ModulePassManager MPM;
  MPM.addPass(createModuleToFunctionPassAdaptor(std::move(FPM)));
  MPM.run(M, MAM);
  return !Changed;
}

int llvm::compileModuleWithNewPM(
    StringRef Arg0, std::unique_ptr<Module> M, std::unique_ptr<MIRParser> MIR,
    std::unique_ptr<TargetMachine> Target, std::unique_ptr<ToolOutputFile> Out,
    std::unique_ptr<ToolOutputFile> DwoOut, LLVMContext &Context,
    const TargetLibraryInfoImpl &TLII, VerifierKind VK, StringRef PassPipeline,
    ArrayRef<PassPlugin> PassPlugins, CodeGenFileType FileType) {

  raw_pwrite_stream *OS = &Out->os();

  std::unique_ptr<buffer_ostream> BOS;
  if (codegen::getFileType(Context.getLibraryOptions()) !=
          CodeGenFileType::AssemblyFile &&
      !Out->os().supportsSeeking()) {
    BOS = std::make_unique<buffer_ostream>(Out->os());
    OS = BOS.get();
  }

  // Fetch options from TargetPassConfig
  CGPassBuilderOption Opt = getCGPassBuilderOption(*Target);
  Opt.DisableVerify = VK != VerifierKind::InputOutput;
  if (VK == VerifierKind::EachPass)
    Opt.VerifyMachineCode = MachineVerifierMode::Each;
  Opt.DebugPM = DebugPM;
  Opt.RegAlloc = RegAlloc;

  MachineModuleInfo MMI(Target.get());

  PassInstrumentationCallbacks PIC;
  if (!PassPipeline.empty()) {
    auto Info = ExitOnErr(TargetPassConfig::getStartStopInfo(*Target, PIC));
    if (Info.isLimited()) {
      WithColor::error(errs(), Arg0)
          << "--passes cannot be used with " << Info.getLimitReason() << ".\n";
      return 1;
    }
  }
  StandardInstrumentations SI(Context, Opt.DebugPM,
                              VK == VerifierKind::EachPass);
  registerCodeGenCallback(PIC, *Target);

  MachineFunctionAnalysisManager MFAM;
  LoopAnalysisManager LAM;
  FunctionAnalysisManager FAM;
  CGSCCAnalysisManager CGAM;
  ModuleAnalysisManager MAM;

  FAM.registerPass([&] { return TargetLibraryAnalysis(TLII); });

  MAM.registerPass([&] {
    const TargetOptions &Options = Target->Options;
    return RuntimeLibraryAnalysis(Options.MCOptions.ABIName, Options.VecLib);
  });

  MAM.registerPass([&] { return MachineModuleAnalysis(MMI); });

  PassBuilder PB(Context, Target.get(), std::nullopt, std::nullopt, &PIC);
  for (auto &PassPlugin : PassPlugins)
    PassPlugin.registerPassBuilderCallbacks(PB);
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.registerMachineFunctionAnalyses(MFAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM, &MFAM);
  SI.registerCallbacks(PIC, &MAM);

  ModulePassManager MPM;

  if (!PassPipeline.empty()) {
    // Construct a custom pass pipeline that starts after instruction
    // selection.

    if (!MIR) {
      WithColor::error(errs(), Arg0) << "-passes is for .mir file only.\n";
      return 1;
    }

    // FIXME: verify that there are no IR passes.
    ExitOnErr(PB.parsePassPipeline(MPM, PassPipeline));
    if (Opt.VerifyMachineCode == MachineVerifierMode::End)
      MPM.addPass(createModuleToFunctionPassAdaptor(
          createFunctionToMachineFunctionPassAdaptor(MachineVerifierPass())));
    MPM.addPass(PrintMIRPass(*OS));

  } else {
    ExitOnErr(Target->buildCodeGenPipeline(
        MPM, MAM, *OS, DwoOut ? &DwoOut->os() : nullptr, FileType, Opt,
        MMI.getContext(), &PIC));
  }

  // If user only wants to print the pipeline, print it before parsing the MIR.
  if (std::optional<PrintPipelinePassesFormat> Format =
          PB.getPrintPipelinePasses()) {
    std::string PipelineStr;
    raw_string_ostream OS(PipelineStr);
    MPM.printPipeline(OS, [&PIC](StringRef ClassName) {
      auto PassName = PIC.getPassNameForClassName(ClassName);
      return PassName.empty() ? ClassName : PassName;
    });
    printFormattedPipelinePasses(outs(), PipelineStr, *Format);
    outs() << '\n';
    return 0;
  }

  if (MIR && MIR->parseMachineFunctions(*M, MAM))
    return 1;

  // Before executing passes, print the final values of the LLVM options.
  cl::PrintOptionValues();

  MPM.run(*M, MAM);

  if (Context.getDiagHandlerPtr()->HasErrors)
    return 1;

  // Declare success.
  Out->keep();
  if (DwoOut)
    DwoOut->keep();

  return 0;
}
