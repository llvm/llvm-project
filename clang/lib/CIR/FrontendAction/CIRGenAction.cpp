//===--- CIRGenAction.cpp - LLVM Code generation Frontend Action ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/FrontendAction/CIRGenAction.h"
#include "CIRDiagnosticHandler.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ExprCXX.h"
#include "clang/Basic/DiagnosticCodeGen.h"
#include "clang/Basic/DiagnosticFrontend.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/CIR/CIRGenerator.h"
#include "clang/CIR/CIRToCIRPasses.h"
#include "clang/CIR/Dialect/Analysis/CIRBlockAddressAnalysis.h"
#include "clang/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/InitAllDialects.h"
#include "clang/CIR/LowerToLLVM.h"
#include "clang/CodeGen/BackendUtil.h"
#include "clang/CodeGen/ModuleLinker.h"
#include "clang/CodeGenUtils/BackendDiagnosticHandler.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaConsumer.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Frontend/Offloading/OffloadWrapper.h"
#include "llvm/IR/DiagnosticHandler.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/raw_ostream.h"

using namespace cir;
using namespace clang;

namespace cir {

static BackendAction
getBackendActionFromOutputType(CIRGenAction::OutputType Action) {
  switch (Action) {
  case CIRGenAction::OutputType::EmitCIR:
  case CIRGenAction::OutputType::EmitCIRBC:
    assert(false &&
           "Unsupported output type for getBackendActionFromOutputType!");
    break; // Unreachable, but fall through to report that
  case CIRGenAction::OutputType::EmitAssembly:
    return BackendAction::Backend_EmitAssembly;
  case CIRGenAction::OutputType::EmitBC:
    return BackendAction::Backend_EmitBC;
  case CIRGenAction::OutputType::EmitLLVM:
    return BackendAction::Backend_EmitLL;
  case CIRGenAction::OutputType::EmitObj:
    return BackendAction::Backend_EmitObj;
  }
  // We should only get here if a non-enum value is passed in or we went through
  // the assert(false) case above
  llvm_unreachable("Unsupported output type!");
}

static std::unique_ptr<llvm::Module> lowerFromCIRToLLVMIR(
    mlir::ModuleOp MLIRModule, llvm::LLVMContext &LLVMCtx, bool EnableOpenMP,
    llvm::StringRef mlirSaveTempsOutFile = {},
    llvm::vfs::FileSystem *fs = nullptr, bool enableOptimizations = false,
    bool disableVerification = false) {
  return direct::lowerDirectlyFromCIRToLLVMIR(
      MLIRModule, LLVMCtx, EnableOpenMP, mlirSaveTempsOutFile, fs,
      enableOptimizations, disableVerification);
}

// Print \p MLIRModule the way -emit-cir does, so that CIR emitted from source
// and CIR printed back from ClangIR input use the same form.
static void printCIRModule(mlir::ModuleOp MLIRModule, raw_ostream &OS) {
  mlir::OpPrintingFlags Flags;
  Flags.enableDebugInfo(/*enable=*/true, /*prettyForm=*/false);
  MLIRModule->print(OS, Flags);
}

// Reads the device binary named by -foffload-include-binary and embeds it
// into the host module. wrapSYCLBinaries also appends the registration ctor
// at priority 101 when no registration-function out-param is supplied.
static void embedSYCLDeviceBinary(CompilerInstance &CI, llvm::Module &M) {
  StringRef fileName = CI.getCodeGenOpts().OffloadBinaryToEmbedFile;
  auto bufferOrErr = CI.getVirtualFileSystem().getBufferForFile(fileName);
  if (std::error_code ec = bufferOrErr.getError()) {
    CI.getDiagnostics().Report(diag::err_cannot_open_file)
        << fileName << ec.message();
    return;
  }
  std::unique_ptr<llvm::MemoryBuffer> buffer = std::move(bufferOrErr.get());
  if (llvm::Error err = llvm::offloading::wrapSYCLBinaries(
          M, ArrayRef<char>(buffer->getBufferStart(), buffer->getBufferSize()),
          /*IsFinalizedImage=*/true)) {
    CI.getDiagnostics().Report(diag::err_fe_error_backend)
        << llvm::toString(std::move(err));
    return;
  }
}

// Runs the CIR-to-CIR pipeline on \p MlirModule unless -clangir-disable-passes
// is given.
static mlir::LogicalResult runCIRPipeline(const FrontendOptions &FEOpts,
                                          const CodeGenOptions &CGO,
                                          mlir::ModuleOp MlirModule,
                                          mlir::MLIRContext &MlirCtx) {
  if (FEOpts.ClangIRDisablePasses)
    return mlir::success();
  const bool EnableLibOpt =
      FEOpts.ClangIRLibOptEnabled && (CGO.OptimizationLevel > 0);
  return runCIRToCIRPasses(
      MlirModule, MlirCtx, !FEOpts.ClangIRDisableCIRVerifier,
      FEOpts.ClangIREnableIdiomRecognizer, CGO.OptimizationLevel > 0,
      EnableLibOpt, FEOpts.ClangIRLibOptOptions,
      FEOpts.ClangIRCallConvLowering);
}

// Emits the output requested by \p Action for \p MlirModule, a CIR module that
// has been through the CIR-to-CIR pipeline. Language facts are read from the
// module's #cir.lowering_options and target facts from \p CI, so this
// does not need an ASTContext and can also run on CIR loaded from a file.
// \p AddFunctionSourceLocations, if set, runs on the lowered LLVM module
// before linking.
static void emitCIRModuleOutput(
    CIRGenAction::OutputType Action, CompilerInstance &CI,
    mlir::ModuleOp MlirModule, llvm::LLVMContext &LLVMCtx,
    SmallVectorImpl<::clang::LinkModule> &LinkModules,
    BackendDiagnosticConsumer &DiagConsumer,
    std::unique_ptr<raw_pwrite_stream> OutputStream,
    llvm::function_ref<void(llvm::Module &)> AddFunctionSourceLocations = {}) {
  CodeGenOptions &CGO = CI.getCodeGenOpts();
  switch (Action) {
  case CIRGenAction::OutputType::EmitCIR:
    if (OutputStream && MlirModule)
      printCIRModule(MlirModule, *OutputStream);
    break;
  case CIRGenAction::OutputType::EmitCIRBC:
    if (OutputStream && MlirModule &&
        failed(mlir::writeBytecodeToFile(MlirModule, *OutputStream)) &&
        !CI.getDiagnostics().hasErrorOccurred())
      CI.getDiagnostics().Report(diag::err_cir_bc_write_failed);
    break;
  case CIRGenAction::OutputType::EmitLLVM:
  case CIRGenAction::OutputType::EmitBC:
  case CIRGenAction::OutputType::EmitObj:
  case CIRGenAction::OutputType::EmitAssembly: {
    StringRef saveTempsPrefix = CGO.SaveTempsFilePrefix;
    std::string cirSaveTempsOutFile, mlirSaveTempsOutFile;
    if (!saveTempsPrefix.empty()) {
      SmallString<128> stem(saveTempsPrefix);
      llvm::sys::path::replace_extension(stem, "cir");
      cirSaveTempsOutFile = std::string(stem);
      llvm::sys::path::replace_extension(stem, "mlir");
      mlirSaveTempsOutFile = std::string(stem);
    }

    if (!cirSaveTempsOutFile.empty()) {
      std::error_code ec;
      llvm::raw_fd_ostream out(cirSaveTempsOutFile, ec);
      if (!ec)
        MlirModule->print(out);
    }

    // If errors occurred during codegen, stop before running the backend.
    if (CI.getDiagnostics().hasErrorOccurred())
      return;

    // Read the lowering facts before lowering rewrites the module. Without the
    // attribute (e.g. hand-written CIR) every fact defaults to off.
    auto LangOptsAttr = MlirModule->getAttrOfType<cir::LoweringOptionsAttr>(
        cir::CIRDialect::getLoweringOptionsAttrName());
    const bool EnableOpenMP = LangOptsAttr && LangOptsAttr.getOpenmp();

    // Route LLVM backend diagnostics (optimization remarks, unsupported
    // features, inline-asm errors, etc.) through clang diagnostics for
    // the remainder of the LLVM-emitting pipeline.
    std::unique_ptr<llvm::DiagnosticHandler> OldDiagnosticHandler =
        LLVMCtx.getDiagnosticHandler();
    llvm::scope_exit RestoreDiagnosticHandler([&]() {
      LLVMCtx.setDiagnosticHandler(std::move(OldDiagnosticHandler));
    });
    LLVMCtx.setDiagnosticHandler(DiagConsumer.createDiagnosticHandler());

    // Backend components (e.g. the inline-asm parser) reach the filesystem
    // through the context's VFS, which must be set to stay within the IO
    // sandbox.
    LLVMCtx.setVirtualFileSystem(CI.getVirtualFileSystemPtr());

    // Enable the llvm-simplify-cfg pass when optimizations are on
    // (-O1 and up); at -O0 the lowered IR keeps its raw shape.
    std::unique_ptr<llvm::Module> LLVMModule =
        lowerFromCIRToLLVMIR(MlirModule, LLVMCtx, EnableOpenMP,
                             mlirSaveTempsOutFile, &CI.getVirtualFileSystem(),
                             /*enableOptimizations=*/CGO.OptimizationLevel > 0,
                             /*disableVerification=*/!CGO.VerifyModule);
    if (!LLVMModule) {
      // Lowering errors are already routed through the MLIR diagnostic
      // handler. Only emit the generic error if nothing was reported.
      if (!CI.getDiagnostics().hasErrorOccurred())
        CI.getDiagnostics().Report(diag::err_cir_to_llvm_lowering_failed);
      return;
    }

    LLVMModule->setDataLayout(CI.getTarget().getDataLayoutString());

    if (AddFunctionSourceLocations)
      AddFunctionSourceLocations(*LLVMModule);

    if (linkInModules(*LLVMModule, LinkModules, CGO, CI.getLangOpts(),
                      CI.getTargetOpts(), DiagConsumer))
      return;

    const LangOptions &LangOpts = CI.getLangOpts();

    // Embed the offloaded SYCL device binary into the host module.
    if (LangOpts.SYCLIsHost && !CGO.OffloadBinaryToEmbedFile.empty())
      embedSYCLDeviceBinary(CI, *LLVMModule);

    // CUDA, HIP and OpenMP offloading rely on host-side offload entries that
    // are not emitted on the ClangIR path yet, so embedding their device
    // objects would produce a host object that cannot be registered.
    // LangOptions::CUDA is also set for HIP.
    if (!CGO.OffloadObjects.empty() &&
        (LangOpts.CUDA || !LangOpts.OMPTargetTriples.empty())) {
      DiagnosticsEngine &Diags = CI.getDiagnostics();
      Diags.Report(Diags.getCustomDiagID(
          DiagnosticsEngine::Error,
          "ClangIR code gen Not Yet Implemented: embedding offload objects "
          "for CUDA, HIP or OpenMP offloading"));
      return;
    }

    // If there is device offloading code embed it in the host now.
    EmbedObject(LLVMModule.get(), CGO, CI.getVirtualFileSystem(),
                CI.getDiagnostics());

    EmbedBitcode(LLVMModule.get(), CGO, llvm::MemoryBufferRef());

    BackendAction BEAction = getBackendActionFromOutputType(Action);
    emitBackendOutput(CI, CGO, LLVMModule.get(), BEAction,
                      CI.getVirtualFileSystemPtr(), std::move(OutputStream));
    break;
  }
  }
}

/// Whether the last statement of `fd` calls a function Sema inferred to always
/// throw, which Sema exempts from -Wreturn-type. Like Sema, this does not look
/// into coroutine bodies.
// TODO: CIRGen does not carry InferredNoReturnAttr yet, so this reads the AST.
// Once a FuncOp attribute records it, check the call on CIR in the analysis
// and remove this helper.
static bool endsInThrowingCall(const FunctionDecl *fd) {
  const auto *cs = dyn_cast<CompoundStmt>(fd->getBody());
  if (!cs || cs->body_empty())
    return false;
  const Stmt *last = cs->body_back();
  if (const auto *ewc = dyn_cast<ExprWithCleanups>(last))
    last = ewc->getSubExpr();
  const auto *call = dyn_cast<CallExpr>(last);
  const FunctionDecl *callee = call ? call->getDirectCallee() : nullptr;
  return callee && callee->hasAttr<InferredNoReturnAttr>();
}

/// The diag::FalloffFunctionKind of `func`.
static unsigned getFalloffKind(cir::FuncOp func) {
  if (func.getLambda())
    return diag::FalloffFunctionKind::Lambda;
  if (func.getCoroutineKind())
    return diag::FalloffFunctionKind::Coroutine;
  return diag::FalloffFunctionKind::Function;
}

/// Runs `funcPass`, the analysis behind one family of analysis-based
/// warnings, on every function of `module`.
///
/// The functions run in parallel when the context allows threads, each with its
/// own analysis cache; a module pass first caches the module analyses that
/// function analyses read. The passes only read the module, so it is not
/// verified again. Clang diagnostics are not thread-safe, so the pass records
/// its results and the caller reports them after the run.
static mlir::LogicalResult
runAnalysisWarningPass(mlir::ModuleOp module,
                       std::unique_ptr<mlir::Pass> funcPass) {
  mlir::PassManager pm(module.getContext());
  pm.addPass(createGlobalBlockAddressesPass());
  pm.addNestedPass<cir::FuncOp>(std::move(funcPass));
  pm.enableVerifier(false);
  // Fails only when clang did not register the options.
  (void)mlir::applyPassManagerCLOptions(pm);
  return pm.run(module);
}

namespace {

/// Classifies how control can leave the functions -Wreturn-type checks. Each
/// selected function has a slot in `results`, fixed before the pass manager
/// runs; an instance writes only the slots of the functions it runs on, so
/// instances running in parallel share no mutable state.
class ReturnTypeWarningsPass
    : public mlir::PassWrapper<ReturnTypeWarningsPass,
                               mlir::OperationPass<cir::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReturnTypeWarningsPass)

  ReturnTypeWarningsPass(const llvm::DenseMap<cir::FuncOp, unsigned> &slots,
                         llvm::MutableArrayRef<FunctionExitResult> results)
      : slots(&slots), results(results) {}

  llvm::StringRef getArgument() const final {
    return "cir-return-type-warnings";
  }
  llvm::StringRef getDescription() const final {
    return "Analyze the functions -Wreturn-type checks";
  }

  void runOnOperation() override {
    auto it = slots->find(getOperation());
    if (it != slots->end())
      results[it->second] = getAnalysis<FunctionExitAnalysis>().getResult();
    markAllAnalysesPreserved();
  }

private:
  const llvm::DenseMap<cir::FuncOp, unsigned> *slots;
  llvm::MutableArrayRef<FunctionExitResult> results;
};

} // namespace

/// Issue -Wreturn-type from ClangIR's function exit analysis. Fails if the pass
/// manager does.
static mlir::LogicalResult issueReturnTypeWarnings(CompilerInstance &ci,
                                                   CIRGenerator &gen) {
  llvm::TimeTraceScope scope("ClangIR return-type warnings");
  DiagnosticsEngine &diags = ci.getDiagnostics();
  const LangOptions &langOpts = ci.getLangOpts();
  auto getDiagID = [&](cir::FuncOp func, const FunctionDecl *fd) -> unsigned {
    if (!func.getLambda() && !langOpts.CPlusPlus && !langOpts.C99 &&
        fd->isMain())
      return diag::ext_main_no_return;
    return diag::warn_falloff_nonvoid;
  };

  // Like Sema, analyze only the functions that can get the warning. A
  // constructor or destructor may have several CIR functions, so only the
  // first one is analyzed. Decl lookup and diagnostic state are read here,
  // before the pass manager runs.
  mlir::ModuleOp module = gen.getModule();
  llvm::DenseMap<cir::FuncOp, unsigned> slots;
  llvm::SmallVector<const FunctionDecl *> decls;
  llvm::SmallPtrSet<const FunctionDecl *, 8> seen;
  for (cir::FuncOp func : module.getOps<cir::FuncOp>()) {
    if (func.getBody().empty() || !mustReturnValue(func))
      continue;
    const auto *fd = dyn_cast_or_null<FunctionDecl>(
        gen.getDeclForMangledName(func.getSymName()));
    if (!fd || diags.isIgnored(getDiagID(func, fd), fd->getLocation()) ||
        endsInThrowingCall(fd) || !seen.insert(fd).second)
      continue;
    slots.try_emplace(func, decls.size());
    decls.push_back(fd);
  }
  if (decls.empty())
    return mlir::success();

  llvm::SmallVector<FunctionExitResult> results(decls.size());
  if (mlir::failed(runAnalysisWarningPass(
          module, std::make_unique<ReturnTypeWarningsPass>(slots, results))))
    return mlir::failure();

  for (auto [fd, result] : llvm::zip_equal(decls, results)) {
    if (!result.mayReachEndWithoutValue())
      continue;
    diags.Report(fd->getBody()->getEndLoc(), getDiagID(result.func, fd))
        << getFalloffKind(result.func)
        << (result.kind == FunctionExitKind::MayReachEnd);

    // The CFG check runs while the function is instantiated, so its
    // diagnostic carries this note.
    if (fd->isTemplateInstantiation())
      diags.Report(fd->getPointOfInstantiation(),
                   fd->getPrimaryTemplate()
                       ? diag::note_function_template_spec_here
                       : diag::note_template_member_function_here)
          << fd;
  }
  return mlir::success();
}

class CIRGenConsumer : public clang::SemaConsumer {

  void anchor() override;

  CIRGenAction::OutputType Action;

  CompilerInstance &CI;

  std::unique_ptr<raw_pwrite_stream> OutputStream;

  ASTContext *Context{nullptr};
  IntrusiveRefCntPtr<llvm::vfs::FileSystem> FS;
  std::unique_ptr<CIRGenerator> Gen;
  const FrontendOptions &FEOptions;
  CodeGenOptions &CGO;

  llvm::LLVMContext &LLVMCtx;
  SmallVectorImpl<::clang::LinkModule> &LinkModules;

  std::optional<CIRDiagnosticHandler> MLIRDiagHandler;

  // Translates LLVM backend diagnostics (raised while lowering CIR to LLVM
  // IR and while running emitBackendOutput) into clang diagnostics; shared
  // with classic CodeGen's BackendConsumer.
  BackendDiagnosticConsumer DiagConsumer;

  // The analysis-based warnings Sema left to this consumer.
  ClangIRAnalysisWarningSet IssuedAnalysisWarnings;

public:
  CIRGenConsumer(CIRGenAction::OutputType Action, CompilerInstance &CI,
                 CodeGenOptions &CGO, std::unique_ptr<raw_pwrite_stream> OS,
                 llvm::LLVMContext &LLVMCtx,
                 SmallVectorImpl<::clang::LinkModule> &LinkModules)
      : Action(Action), CI(CI), OutputStream(std::move(OS)),
        FS(&CI.getVirtualFileSystem()),
        Gen(std::make_unique<CIRGenerator>(CI.getDiagnostics(), std::move(FS),
                                           CI.getCodeGenOpts())),
        FEOptions(CI.getFrontendOpts()), CGO(CGO), LLVMCtx(LLVMCtx),
        LinkModules(LinkModules),
        DiagConsumer(CI.getDiagnostics(), CI.getCodeGenOpts()) {}

  void Initialize(ASTContext &Ctx) override {
    assert(!Context && "initialized multiple times");
    Context = &Ctx;
    DiagConsumer.setSourceManager(&Ctx.getSourceManager());
    Gen->Initialize(Ctx);
    // Install the MLIR diagnostic handler now that CIRGenerator owns its
    // MLIRContext. Lifetime is tied to this consumer, which spans CIRGen,
    // CIR-to-CIR passes, and CIR-to-LLVM lowering.
    MLIRDiagHandler.emplace(&Gen->getMLIRContext(), CI.getDiagnostics(),
                            CI.getSourceManager(), CI.getFileManager());
  }

  void InitializeSema(Sema &S) override {
    // Sema leaves these warnings to this consumer.
    S.AnalysisWarnings.setIssuedByClangIR(FEOptions.ClangIRAnalysisWarnings);
    IssuedAnalysisWarnings = FEOptions.ClangIRAnalysisWarnings;
  }

  bool HandleTopLevelDecl(DeclGroupRef D) override {
    Gen->HandleTopLevelDecl(D);
    return true;
  }

  void HandleCXXStaticMemberVarInstantiation(clang::VarDecl *VD) override {
    Gen->HandleCXXStaticMemberVarInstantiation(VD);
  }

  void HandleOpenACCRoutineReference(const FunctionDecl *FD,
                                     const OpenACCRoutineDecl *RD) override {
    Gen->HandleOpenACCRoutineReference(FD, RD);
  }

  void HandleInlineFunctionDefinition(FunctionDecl *D) override {
    Gen->HandleInlineFunctionDefinition(D);
  }

  void HandleTranslationUnit(ASTContext &C) override {
    Gen->HandleTranslationUnit(C);

    if (!FEOptions.ClangIRDisableCIRVerifier) {
      if (!Gen->verifyModule()) {
        // Verifier output already routed through ClangIRDiagnosticHandler.
        // Only emit the generic fatal if nothing more specific was reported.
        if (!CI.getDiagnostics().hasErrorOccurred())
          CI.getDiagnostics().Report(
              diag::err_cir_verification_failed_pre_passes);
        llvm::report_fatal_error(
            "CIR codegen: module verification error before running CIR passes");
        return;
      }
    }

    // The analyses need CIRGen output, before passes rewrite it, and run even
    // with -clangir-disable-passes. Each warning family runs its own pass
    // manager and reports right after it, so analyses cached in one run are
    // not shared with the next. Like a Sema error, a warning promoted to an
    // error stops compilation before the next family.
    if (IssuedAnalysisWarnings.contains(ClangIRAnalysisWarning::ReturnType) &&
        !CI.getDiagnostics().hasErrorOccurred()) {
      if (mlir::failed(issueReturnTypeWarnings(CI, *Gen))) {
        if (!CI.getDiagnostics().hasErrorOccurred())
          CI.getDiagnostics().Report(diag::err_cir_analysis_warnings_failed);
        return;
      }
      if (CI.getDiagnostics().hasErrorOccurred())
        return;
    }

    mlir::ModuleOp MlirModule = Gen->getModule();
    mlir::MLIRContext &MlirCtx = Gen->getMLIRContext();

    if (runCIRPipeline(FEOptions, CGO, MlirModule, MlirCtx).failed()) {
      // Pass-side errors already routed through ClangIRDiagnosticHandler.
      // Skip the generic catch-all if a specific diagnostic was emitted.
      if (!CI.getDiagnostics().hasErrorOccurred())
        CI.getDiagnostics().Report(diag::err_cir_to_cir_transform_failed);
      return;
    }

    // CIRGen-only step: map the emitted LLVM functions back to their source
    // declarations so backend diagnostics point at the original source.
    auto AddFunctionSourceLocations = [&](llvm::Module &LLVMModule) {
      for (llvm::Function &F : LLVMModule.functions())
        if (const Decl *FD = Gen->getDeclForMangledName(F.getName()))
          DiagConsumer.addFunctionSourceLocation(
              F.getName(), FD->getASTContext().getFullLoc(FD->getLocation()));
    };
    emitCIRModuleOutput(Action, CI, MlirModule, LLVMCtx, LinkModules,
                        DiagConsumer, std::move(OutputStream),
                        AddFunctionSourceLocations);
  }

  void HandleTagDeclDefinition(TagDecl *D) override {
    PrettyStackTraceDecl CrashInfo(D, SourceLocation(),
                                   Context->getSourceManager(),
                                   "CIR generation of declaration");
    Gen->HandleTagDeclDefinition(D);
  }

  void HandleTagDeclRequiredDefinition(const TagDecl *D) override {
    Gen->HandleTagDeclRequiredDefinition(D);
  }

  void CompleteTentativeDefinition(VarDecl *D) override {
    Gen->CompleteTentativeDefinition(D);
  }

  void HandleVTable(CXXRecordDecl *RD) override { Gen->HandleVTable(RD); }
};
} // namespace cir

void CIRGenConsumer::anchor() {}

CIRGenAction::CIRGenAction(OutputType Act) : Action(Act) {}

CIRGenAction::~CIRGenAction() { MLIRMod.release(); }

bool CIRGenAction::BeginSourceFileAction(CompilerInstance &CI) {
  Ctx = std::make_unique<llvm::LLVMContext>(&CI.getLibraryOptions());
  Ctx->setVirtualFileSystem(CI.getVirtualFileSystemPtr());
  if (clang::loadLinkModules(CI, *Ctx, LinkModules,
                             /*OnlyInternalized=*/false))
    return false;
  return ASTFrontendAction::BeginSourceFileAction(CI);
}

static std::unique_ptr<raw_pwrite_stream>
getOutputStream(CompilerInstance &CI, StringRef InFile,
                CIRGenAction::OutputType Action);

void CIRGenAction::ExecuteAction() {
  if (getCurrentFileKind().getLanguage() != Language::CIR) {
    ASTFrontendAction::ExecuteAction();
    return;
  }

  CompilerInstance &CI = getCompilerInstance();
  DiagnosticsEngine &Diags = CI.getDiagnostics();
  SourceManager &SM = CI.getSourceManager();

  std::unique_ptr<raw_pwrite_stream> OS = CI.takeOutputStream();
  if (!OS)
    OS = getOutputStream(CI, getCurrentFileOrBufferName(), Action);
  if (!OS)
    return;

  std::optional<llvm::MemoryBufferRef> MainFile =
      SM.getBufferOrNone(SM.getMainFileID());
  if (!MainFile)
    return;

  mlir::MLIRContext MLIRContext;
  cir::registerAllDialects(MLIRContext);

  // Route parser and verifier errors through clang's diagnostics. Parse
  // errors point into the .cir input. Verifier errors use the location of
  // the failing op, which for CIR emitted by CIRGen is a location in the
  // original source file; that file is not loaded in the SourceManager, so
  // the handler reports such errors with the original location as text.
  // TODO: Decide where errors in CIRGen-produced input should point: at the
  // .cir text, or at the original source.
  CIRDiagnosticHandler DiagHandler(&MLIRContext, Diags, SM,
                                   CI.getFileManager());

  mlir::OwningOpRef<mlir::ModuleOp> Module =
      mlir::parseSourceString<mlir::ModuleOp>(MainFile->getBuffer(),
                                              mlir::ParserConfig(&MLIRContext),
                                              MainFile->getBufferIdentifier());
  if (!Module) {
    if (!Diags.hasErrorOccurred())
      Diags.Report(diag::err_invalid_cir);
    return;
  }

  // CIR is lowered for the target ABI of its own triple, so a module emitted
  // for a different target cannot be retargeted by overriding its triple.
  auto ModuleTriple = mlir::dyn_cast_if_present<mlir::StringAttr>(
      (*Module)->getAttr(cir::CIRDialect::getTripleAttrName()));
  if (!ModuleTriple) {
    Diags.Report(diag::err_cir_input_missing_triple);
    return;
  }
  const std::string &TargetTriple = CI.getTarget().getTriple().str();
  if (ModuleTriple.getValue() != TargetTriple) {
    Diags.Report(diag::err_cir_input_triple_mismatch)
        << ModuleTriple.getValue() << TargetTriple;
    return;
  }

  // ClangIR input may already have been through the pipeline in an earlier
  // invocation (e.g. -emit-cir). Its passes are safe to rerun, so run it whole.
  if (runCIRPipeline(CI.getFrontendOpts(), CI.getCodeGenOpts(), *Module,
                     MLIRContext)
          .failed()) {
    if (!Diags.hasErrorOccurred())
      Diags.Report(diag::err_cir_to_cir_transform_failed);
    return;
  }
  BackendDiagnosticConsumer DiagConsumer(Diags, CI.getCodeGenOpts());
  DiagConsumer.setSourceManager(&SM);
  emitCIRModuleOutput(Action, CI, *Module, *Ctx, LinkModules, DiagConsumer,
                      std::move(OS));
}

static std::unique_ptr<raw_pwrite_stream>
getOutputStream(CompilerInstance &CI, StringRef InFile,
                CIRGenAction::OutputType Action) {
  switch (Action) {
  case CIRGenAction::OutputType::EmitAssembly:
    return CI.createDefaultOutputFile(false, InFile, "s");
  case CIRGenAction::OutputType::EmitCIR:
    return CI.createDefaultOutputFile(false, InFile, "cir");
  case CIRGenAction::OutputType::EmitCIRBC:
    return CI.createDefaultOutputFile(true, InFile, "cirbc");
  case CIRGenAction::OutputType::EmitLLVM:
    return CI.createDefaultOutputFile(false, InFile, "ll");
  case CIRGenAction::OutputType::EmitBC:
    return CI.createDefaultOutputFile(true, InFile, "bc");
  case CIRGenAction::OutputType::EmitObj:
    return CI.createDefaultOutputFile(true, InFile, "o");
  }
  llvm_unreachable("Invalid CIRGenAction::OutputType");
}

std::unique_ptr<ASTConsumer>
CIRGenAction::CreateASTConsumer(CompilerInstance &CI, StringRef InFile) {
  std::unique_ptr<llvm::raw_pwrite_stream> Out = CI.takeOutputStream();

  if (!Out)
    Out = getOutputStream(CI, InFile, Action);

  auto Result = std::make_unique<cir::CIRGenConsumer>(
      Action, CI, CI.getCodeGenOpts(), std::move(Out), *Ctx, LinkModules);

  return Result;
}

void EmitAssemblyAction::anchor() {}
EmitAssemblyAction::EmitAssemblyAction()
    : CIRGenAction(OutputType::EmitAssembly) {}

void EmitCIRAction::anchor() {}
EmitCIRAction::EmitCIRAction() : CIRGenAction(OutputType::EmitCIR) {}

void EmitCIRBCAction::anchor() {}
EmitCIRBCAction::EmitCIRBCAction() : CIRGenAction(OutputType::EmitCIRBC) {}

void EmitLLVMAction::anchor() {}
EmitLLVMAction::EmitLLVMAction() : CIRGenAction(OutputType::EmitLLVM) {}

void EmitBCAction::anchor() {}
EmitBCAction::EmitBCAction() : CIRGenAction(OutputType::EmitBC) {}

void EmitObjAction::anchor() {}
EmitObjAction::EmitObjAction() : CIRGenAction(OutputType::EmitObj) {}
