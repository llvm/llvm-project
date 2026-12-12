//===-- AnalysisManager.cpp -------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/StaticAnalyzer/Core/PathSensitive/AnalysisManager.h"
#include "clang/Basic/DiagnosticDriver.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"

using namespace clang;
using namespace ento;

void AnalysisManager::anchor() { }

AnalysisManager::AnalysisManager(ASTContext &ASTCtx, Preprocessor &PP,
                                 PathDiagnosticConsumers PDC,
                                 StoreManagerCreator storemgr,
                                 ConstraintManagerCreator constraintmgr,
                                 CheckerManager *checkerMgr,
                                 AnalyzerOptions &Options,
                                 std::unique_ptr<CodeInjector> injector)
    : AnaCtxMgr(
          ASTCtx, Options.UnoptimizedCFG,
          Options.ShouldIncludeImplicitDtorsInCFG,
          /*addInitializers=*/true, Options.ShouldIncludeTemporaryDtorsInCFG,
          Options.ShouldIncludeLifetimeInCFG,
          // Adding LoopExit elements to the CFG is a requirement for loop
          // unrolling.
          Options.ShouldIncludeLoopExitInCFG || Options.ShouldUnrollLoops,
          Options.ShouldIncludeScopesInCFG, Options.ShouldSynthesizeBodies,
          Options.ShouldConditionalizeStaticInitializers,
          /*addCXXNewAllocator=*/true,
          Options.ShouldIncludeRichConstructorsInCFG,
          Options.ShouldElideConstructors,
          /*addVirtualBaseBranches=*/true,
          /*addImplicitCoroutinePromiseConstruction=*/true,
          std::move(injector)),
      Ctx(ASTCtx), PP(PP), LangOpts(ASTCtx.getLangOpts()),
      PathConsumers(std::move(PDC)), CreateStoreMgr(storemgr),
      CreateConstraintMgr(constraintmgr), CheckerMgr(checkerMgr),
      options(Options) {
  SmallVector<StringRef> Extensions;
  if (!Options.UnityBuildFileExtensions.empty())
    Options.UnityBuildFileExtensions.split(Extensions, ';');
  for (StringRef Extension : Extensions) {
    Extension = Extension.trim();
    if (Extension.empty()) {
      ASTCtx.getDiagnostics().Report(diag::err_analyzer_config_invalid_input)
          << "unitybuild-file-extensions" << "a non-empty file extension";
      continue;
    }
    UnityBuildFileExtensions.push_back(Extension);
  }

  AnaCtxMgr.getCFGBuildOptions().setAllAlwaysAdd();
  AnaCtxMgr.getCFGBuildOptions().OmitImplicitValueInitializers = true;
  AnaCtxMgr.getCFGBuildOptions().AddCXXDefaultInitExprInAggregates =
      Options.ShouldIncludeDefaultInitForAggregates;
}

AnalysisManager::~AnalysisManager() {
  FlushDiagnostics();
}

void AnalysisManager::FlushDiagnostics() {
  PathDiagnosticConsumer::FilesMade filesMade;
  for (const auto &Consumer : PathConsumers) {
    Consumer->FlushDiagnostics(&filesMade);
  }
}

bool AnalysisManager::isInCodeFile(SourceLocation SL) const {
  const SourceManager &SM = Ctx.getSourceManager();
  if (SM.isInMainFile(SL))
    return true;

  // Treat configured included source files #include "foo.cpp" same as the
  // main file.
  StringRef FileName = SM.getFilename(SL);
  auto EndsWithExtension = [FileName](StringRef Extension) {
    return FileName.ends_with(Extension);
  };
  if (llvm::any_of(UnityBuildFileExtensions, EndsWithExtension))
    return true;

  // Support the "unified sources" compilation method (eg. WebKit) that
  // involves producing non-header files that include other non-header files.
  // We should be included directly from a UnifiedSource* file
  // and we shouldn't be a header - which is a very safe defensive check.
  SourceLocation IL = SM.getIncludeLoc(SM.getFileID(SL));
  if (!IL.isValid() || !SM.isInMainFile(IL))
    return false;
  // Should rather be "file name starts with", but the current .getFilename
  // includes the full path.
  if (SM.getFilename(IL).contains("UnifiedSource")) {
    // It might be great to reuse FrontendOptions::getInputKindForExtension()
    // but for now it doesn't discriminate between code and header files.
    return llvm::StringSwitch<bool>(SM.getFilename(SL).rsplit('.').second)
        .Cases({"c", "m", "mm", "C", "cc", "cp"}, true)
        .Cases({"cpp", "CPP", "c++", "cxx", "cppm"}, true)
        .Default(false);
  }

  return false;
}
