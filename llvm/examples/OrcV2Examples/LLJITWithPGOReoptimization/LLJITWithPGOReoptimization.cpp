//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// In this example we will reoptimize a module with the profile collected from
// its first version:
//
// 1. Create an LLJIT instance.
// 2. Create a ReOptimizeLayer on top of LLJIT's transform layer.
// 3. Install a ProfileGuidedReoptimizer in the layer.
// 4. Add a module to the layer.
// 5. Call the JIT'd code until it is reoptimized.
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/InProcessPGO.h"
#include "llvm/ExecutionEngine/Orc/JITLinkRedirectableSymbolManager.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/ReOptimizeLayer.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include "../ExampleModules.h"

using namespace llvm;
using namespace llvm::orc;

ExitOnError ExitOnErr;

// Example IR module.
const llvm::StringRef MainMod =
    R"(

  define i32 @sum(i32 %n) {
  entry:
    br label %loop

  loop:
    %i = phi i32 [ 0, %entry ], [ %i.next, %latch ]
    %s = phi i32 [ 0, %entry ], [ %s.body, %latch ]
    %again = icmp ne i32 %i, %n
    br i1 %again, label %body, label %exit

  body:
    %bit = and i32 %i, 1
    %is.odd = icmp ne i32 %bit, 0
    br i1 %is.odd, label %odd, label %even

  odd:
    %s.odd = add i32 %s, 3
    br label %latch

  even:
    %s.even = add i32 %s, 5
    br label %latch

  latch:
    %s.body = phi i32 [ %s.odd, %odd ], [ %s.even, %even ]
    %i.next = add i32 %i, 1
    br label %loop

  exit:
    ret i32 %s
  }

)";

int main(int argc, char *argv[]) {
  // Initialize LLVM.
  InitLLVM X(argc, argv);

  InitializeNativeTarget();
  InitializeNativeTargetAsmPrinter();

  ExitOnErr.setBanner(std::string(argv[0]) + ": ");

  // (1) Create LLJIT instance.
  auto J = ExitOnErr(LLJITBuilder().create());
  auto &ES = J->getExecutionSession();
  auto &JD = J->getMainJITDylib();
  auto DL = J->getDataLayout();

  // (2) Create the reoptimization layer, the redirectable symbols it needs
  // and the function that the JIT'd code calls to request reoptimization.
  auto MA =
      ExitOnErr(ES.getExecutorProcessControl().createDefaultMemoryAccess());
  auto RSM = ExitOnErr(JITLinkRedirectableSymbolManager::Create(
      cast<ObjectLinkingLayer>(J->getObjLinkingLayer()), *MA));
  ReOptimizeLayer ROLayer(ES, DL, J->getIRTransformLayer(), *RSM);
  ExitOnErr(ROLayer.addOrcRTLiteSupport(JD, DL));
  ExitOnErr(ROLayer.registerRuntimeFunctions(JD));

  // (3) Install the hooks that instrument the first version of the module
  // and recompile the module at O2 with the collected profile.
  ProfileGuidedReoptimizer PGO;
  ROLayer.setAddProfilerFunc(PGO.addProfilerFunc());
  ROLayer.setReoptimizeFunc(PGO.reoptimizeFunc());

  // (4) Add the module to the reoptimization layer rather than to the LLJIT.
  ExitOnErr(ROLayer.add(JD, ExitOnErr(parseExampleModule(MainMod, "MainMod"))));

  // (5) Look up the JIT'd function and call it. The first ten calls run the
  // instrumented version of the module, the eleventh call reoptimizes it.
  auto SumAddr = ExitOnErr(J->lookup("sum"));
  auto *Sum = SumAddr.toPtr<int (*)(int)>();

  int Result = 0;
  for (unsigned I = 0; I != 10; ++I)
    Result = Sum(5);
  outs() << "sum(5) = " << Result << "\n";
  outs() << "Units reoptimized: " << PGO.getNumReoptimizations() << "\n";

  outs() << "sum(5) = " << Sum(5) << "\n";
  outs() << "Units reoptimized: " << PGO.getNumReoptimizations() << "\n";

  return 0;
}
