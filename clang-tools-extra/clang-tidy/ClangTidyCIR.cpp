//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ClangTidyCIR.h"
#include "ClangTidyDiagnosticConsumer.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTDiagnostic.h"
#include "clang/AST/DeclGroup.h"
#include "clang/Basic/TargetInfo.h"
#include "clang/CIR/CIRGenerator.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/TextDiagnosticBuffer.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>
#include <utility>

namespace clang::tidy {

namespace {

/// Feeds CIRGen the declarations of the translation unit and runs the CIR
/// checks on the verified module. CIRGen reports its errors to a private
/// diagnostics engine, so that a construct it does not support yet ends the
/// CIR analysis of the file without failing the other checks.
class CIRConsumer : public ASTConsumer {
public:
  CIRConsumer(CompilerInstance &Compiler, ClangTidyContext &Context,
              SmallVector<CIRCheck> Checks)
      : FrontendDiags(Compiler.getDiagnostics()), Context(Context),
        Checks(std::move(Checks)),
        Diags(DiagnosticIDs::create(), Compiler.getDiagnosticOpts(), &Collector,
              /*ShouldOwnClient=*/false),
        Generator(Diags, Compiler.getVirtualFileSystemPtr(),
                  Compiler.getCodeGenOpts()) {
    // Keep the implicit move of `return x;` for CIR checks.
    Compiler.getLangOpts().ElideConstructors = false;
  }

  ~CIRConsumer() override {
    // A parse error can leave CIRGen with deferred inline definitions, which
    // it only drops after an error. Report one if the generator is still
    // waiting for the end of the translation unit.
    if (Handler && !Diags.hasErrorOccurred())
      reportError("CIR generation cancelled");
  }

  void Initialize(ASTContext &AST) override {
    if (frontendFailed())
      return;
    // CIRGen does not implement the Microsoft, WebAssembly and XL C++ ABIs
    // yet, and can crash on them, even for C.
    const TargetCXXABI::Kind ABI = AST.getTargetInfo().getCXXABI().getKind();
    if (ABI == TargetCXXABI::Microsoft || ABI == TargetCXXABI::WebAssembly ||
        ABI == TargetCXXABI::XL) {
      reportError("C++ ABI not supported yet");
      return;
    }
    Diags.setSourceManager(&AST.getSourceManager());
    Diags.SetArgToStringFn(FormatASTNodeDiagnosticArgument, &AST);
    Generator.Initialize(AST);
    Generator.enableSourceExprTracking();
    mlir::MLIRContext &MLIR = Generator.getMLIRContext();
    // Keep the work of the analyses on the thread that runs clang-tidy, which
    // may already run one instance per core.
    MLIR.disableMultithreading();
    // A verifier error can print a whole function; its message is enough.
    MLIR.printOpOnDiagnostic(false);
    Handler.emplace(&MLIR, [this](mlir::Diagnostic &D) {
      if (D.getSeverity() == mlir::DiagnosticSeverity::Error)
        reportError(D.str());
    });
  }

  bool HandleTopLevelDecl(DeclGroupRef Group) override {
    if (canGenerate())
      Generator.HandleTopLevelDecl(Group);
    return true;
  }

  void HandleInlineFunctionDefinition(FunctionDecl *D) override {
    if (canGenerate())
      Generator.HandleInlineFunctionDefinition(D);
  }

  void HandleTagDeclDefinition(TagDecl *D) override {
    if (canGenerate())
      Generator.HandleTagDeclDefinition(D);
  }

  void HandleTagDeclRequiredDefinition(const TagDecl *D) override {
    if (canGenerate())
      Generator.HandleTagDeclRequiredDefinition(D);
  }

  void HandleCXXStaticMemberVarInstantiation(VarDecl *D) override {
    if (canGenerate())
      Generator.HandleCXXStaticMemberVarInstantiation(D);
  }

  void CompleteTentativeDefinition(VarDecl *D) override {
    if (canGenerate())
      Generator.CompleteTentativeDefinition(D);
  }

  void HandleVTable(CXXRecordDecl *D) override {
    if (canGenerate())
      Generator.HandleVTable(D);
  }

  void HandleTranslationUnit(ASTContext &AST) override {
    if (canGenerate())
      Generator.HandleTranslationUnit(AST);
    const bool Verified = canGenerate() && Generator.verifyModule();
    // The frontend already reported why the AST cannot be analyzed.
    if (frontendFailed())
      return;
    if (!Verified || Diags.hasErrorOccurred()) {
      StringRef Reason = "module verification failed";
      if (Collector.err_begin() != Collector.err_end())
        Reason = Collector.err_begin()->second;
      Context.diag(Checks.front().Name, "%0: CIR analysis incomplete: %1",
                   DiagnosticIDs::Remark)
          << Context.getCurrentFile() << Reason.split('\n').first;
      return;
    }

    // The module is complete. Stop forwarding declarations, for example from
    // AST deserialization triggered by a check, before lending it out.
    Handler.reset();
    for (const CIRCheck &Check : Checks)
      Check.Run(Generator, AST, Context);
  }

private:
  void reportError(StringRef Message) {
    Diags.Report(Diags.getCustomDiagID(DiagnosticsEngine::Error, "%0"))
        << Message;
  }

  /// Whether the frontend reported errors that leave the AST unusable.
  /// Warnings promoted to errors by -Werror still leave it usable, unless
  /// -Wfatal-errors makes them fatal, which hides the errors after them.
  bool frontendFailed() const {
    return FrontendDiags.hasUncompilableErrorOccurred() ||
           FrontendDiags.hasFatalErrorOccurred();
  }

  bool canGenerate() const {
    return Handler && !frontendFailed() && !Diags.hasErrorOccurred();
  }

  DiagnosticsEngine &FrontendDiags;
  ClangTidyContext &Context;
  SmallVector<CIRCheck> Checks;
  TextDiagnosticBuffer Collector;
  DiagnosticsEngine Diags;
  cir::CIRGenerator Generator;
  /// Set while CIR is generated. Destroyed before the generator destroys the
  /// MLIR context.
  std::optional<mlir::ScopedDiagnosticHandler> Handler;
};

} // namespace

std::unique_ptr<ASTConsumer>
createCIRConsumer(CompilerInstance &Compiler, ClangTidyContext &Context,
                  llvm::ArrayRef<CIRCheck> Checks) {
  SmallVector<CIRCheck> Enabled;
  for (const CIRCheck &Check : Checks)
    if (Context.isCheckEnabled(Check.Name) &&
        (!Check.IsLanguageVersionSupported ||
         Check.IsLanguageVersionSupported(Compiler.getLangOpts())))
      Enabled.push_back(Check);
  if (Enabled.empty())
    return nullptr;
  return std::make_unique<CIRConsumer>(Compiler, Context, std::move(Enabled));
}

} // namespace clang::tidy
