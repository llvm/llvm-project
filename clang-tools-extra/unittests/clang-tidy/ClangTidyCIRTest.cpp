//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ClangTidyCIR.h"
#include "ClangTidy.h"
#include "mlir/IR/BuiltinOps.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/ExprCXX.h"
#include "clang/Basic/SourceManager.h"
#include "clang/CIR/CIRGenerator.h"
#include "clang/CIR/Dialect/Analysis/CIRFunctionExitAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/Tooling/CompilationDatabase.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/VirtualFileSystem.h"
#include "llvm/Testing/Support/SupportHelpers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace clang::tidy {
namespace {

class ClangTidyCIRTest : public testing::Test {
protected:
  void addFile(StringRef Path, StringRef Code) {
    FS->addFile(Path, 0, llvm::MemoryBuffer::getMemBufferCopy(Code));
    Files.push_back(Path.str());
  }

  /// Run clang-tidy on the added files, with `Checks` available as CIR checks
  /// and `Filter` as the Checks option.
  std::vector<ClangTidyError> run(ArrayRef<CIRCheck> Checks,
                                  StringRef Filter = "-*,test-cir-*",
                                  ArrayRef<std::string> ExtraArgs = {}) {
    ClangTidyOptions Options;
    Options.Checks = Filter.str();
    Options.ExtraArgs.emplace(ExtraArgs.begin(), ExtraArgs.end());
    ClangTidyContext Context(std::make_unique<DefaultOptionsProvider>(
        ClangTidyGlobalOptions(), Options));
    tooling::FixedCompilationDatabase DB("/", {"--target=x86_64-linux-gnu"});
    auto CreateConsumer = [&](CompilerInstance &Compiler,
                              ClangTidyContext &Context) {
      std::unique_ptr<ASTConsumer> Consumer =
          createCIRConsumer(Compiler, Context, Checks);
      if (Consumer)
        ++ConsumersCreated;
      return Consumer;
    };
    auto Overlay = llvm::makeIntrusiveRefCnt<llvm::vfs::OverlayFileSystem>(FS);
    return runClangTidy(Context, DB, Files, Overlay, /*ApplyAnyFix=*/false,
                        /*EnableCheckProfile=*/false, /*StoreCheckProfile=*/{},
                        /*Quiet=*/true, CreateConsumer);
  }

  llvm::IntrusiveRefCntPtr<llvm::vfs::InMemoryFileSystem> FS =
      llvm::makeIntrusiveRefCnt<llvm::vfs::InMemoryFileSystem>();
  std::vector<std::string> Files;
  unsigned ConsumersCreated = 0;
};

TEST_F(ClangTidyCIRTest, EnabledChecksShareOneVerifiedModule) {
  addFile("/test.cpp", "int f(bool b) { if (b) return 1; }");
  mlir::Operation *FirstModule = nullptr;
  unsigned Runs = 0;
  auto Analyze = [&](const cir::CIRGenerator &Generator, ASTContext &,
                     ClangTidyContext &) {
    mlir::ModuleOp Module = Generator.getModule();
    if (Runs++ == 0)
      FirstModule = Module.getOperation();
    else
      EXPECT_EQ(FirstModule, Module.getOperation());
    auto Results = cir::analyzeFunctionExits(Module);
    ASSERT_EQ(1u, Results.size());
    EXPECT_EQ(cir::FunctionExitKind::MayReachEnd, Results.front().kind);
  };
  // Only the checks matched by the filter run, on the module generated once.
  auto Errors = run({{"test-cir-a", Analyze},
                     {"test-cir-b", Analyze},
                     {"other-check", Analyze}});
  EXPECT_EQ(2u, Runs);
  EXPECT_EQ(1u, ConsumersCreated);
  EXPECT_TRUE(Errors.empty());
}

TEST_F(ClangTidyCIRTest, MapsOperationsBackToTheAST) {
  addFile("/test.cpp", R"cpp(
struct S {
  S();
  S(const S &);
  ~S();
  int size() const;
  int value;
  unsigned flag : 1;
  int &ref;
};
int copy(const S &s) { S c(s); return c.size() + c.value + c.flag + c.ref; }
)cpp");
  std::vector<std::string> Calls;
  std::vector<std::string> Variables;
  std::vector<std::string> Members;
  auto Analyze = [&](const cir::CIRGenerator &Generator, ASTContext &,
                     ClangTidyContext &) {
    Generator.getModule().walk([&](cir::AllocaOp Alloca) {
      if (const Decl *D = Generator.getSourceDecl(Alloca)) {
        const auto *VD = dyn_cast<VarDecl>(D);
        ASSERT_NE(nullptr, VD);
        Variables.push_back(VD->getNameAsString());
      }
    });
    Generator.getModule().walk([&](cir::GetMemberOp Member) {
      const auto *E =
          dyn_cast_or_null<MemberExpr>(Generator.getSourceExpr(Member));
      ASSERT_NE(nullptr, E);
      Members.push_back(E->getMemberDecl()->getNameAsString());
    });
    Generator.getModule().walk([&](cir::CallOp Call) {
      // The call of the destructor has no source expression.
      const Expr *E = Generator.getSourceExpr(Call);
      if (const auto *Construct = dyn_cast_or_null<CXXConstructExpr>(E))
        Calls.push_back(Construct->getConstructor()->getNameAsString());
      else if (const auto *Member = dyn_cast_or_null<CXXMemberCallExpr>(E))
        Calls.push_back(Member->getMethodDecl()->getNameAsString());
      else
        EXPECT_EQ(nullptr, E);
    });
  };
  EXPECT_TRUE(run({{"test-cir-check", Analyze}}).empty());
  EXPECT_THAT(Calls, testing::ElementsAre("S", "size"));
  EXPECT_THAT(Variables, testing::ElementsAre("c"));
  EXPECT_THAT(Members, testing::ElementsAre("value", "flag", "ref"));
}

TEST_F(ClangTidyCIRTest, ChecksSelectTheirLanguages) {
  addFile("/test.c", "int f(void) { return 1; }");
  unsigned Runs = 0;
  auto Analyze = [&](const cir::CIRGenerator &, ASTContext &,
                     ClangTidyContext &) { ++Runs; };
  auto CPlusPlus = [](const LangOptions &Lang) { return Lang.CPlusPlus; };
  EXPECT_TRUE(
      run({{"test-cir-cxx", Analyze, CPlusPlus}, {"test-cir-any", Analyze}})
          .empty());
  EXPECT_EQ(1u, Runs);
  // Nothing is generated for a file that no check analyzes.
  EXPECT_TRUE(run({{"test-cir-cxx", Analyze, CPlusPlus}}).empty());
  EXPECT_EQ(1u, ConsumersCreated);
}

TEST_F(ClangTidyCIRTest, MicrosoftABIIsNotSupportedYet) {
  addFile("/test.cpp", "int f() { return 1; }");
  auto Fail = [](const cir::CIRGenerator &, ASTContext &, ClangTidyContext &) {
    ADD_FAILURE() << "analyzed a module for the Microsoft C++ ABI";
  };
  auto Errors = run({{"test-cir-check", Fail}}, "-*,test-cir-check",
                    {"--target=x86_64-pc-windows-msvc"});
  ASSERT_EQ(1u, Errors.size());
  EXPECT_EQ(ClangTidyError::Remark, Errors.front().DiagLevel);
  EXPECT_THAT(Errors.front().Message.Message,
              testing::HasSubstr("C++ ABI not supported yet"));
}

TEST_F(ClangTidyCIRTest, PromotedWarningsKeepTheAnalysis) {
  addFile("/test.cpp", "int f() { int unused; return 1; }");
  unsigned Runs = 0;
  auto Analyze = [&](const cir::CIRGenerator &, ASTContext &,
                     ClangTidyContext &) { ++Runs; };
  // The driver diagnoses the unused linker input and Sema the unused
  // variable. Both become errors, but the AST can still be compiled.
  auto Errors = run({{"test-cir-check", Analyze}}, "-*,test-cir-check",
                    {"-Wall", "-Werror", "-Wl,-z,defs"});
  EXPECT_EQ(1u, Runs);
  ASSERT_EQ(2u, Errors.size());
  for (const ClangTidyError &Error : Errors)
    EXPECT_EQ(ClangTidyError::Error, Error.DiagLevel);
}

TEST_F(ClangTidyCIRTest, FatalErrorsStopTheAnalysis) {
  // The promoted warning is fatal, so the error after it is not reported, but
  // the AST still holds the invalid call.
  addFile("/test.cpp", "#warning stop\nvoid g() { missing(); }");
  auto Fail = [](const cir::CIRGenerator &, ASTContext &, ClangTidyContext &) {
    ADD_FAILURE() << "analyzed after a fatal error";
  };
  auto Errors = run({{"test-cir-check", Fail}}, "-*,test-cir-check",
                    {"-Werror", "-Wfatal-errors"});
  ASSERT_EQ(1u, Errors.size());
  EXPECT_EQ("stop", Errors.front().Message.Message);
}

TEST_F(ClangTidyCIRTest, IncompleteAnalysisDoesNotStopLaterFiles) {
  // Serializing diagnostics wraps the diagnostic consumer for each file.
  llvm::unittest::TempFile Serialized("clang-tidy-cir", "dia", "",
                                      /*Unique=*/true);
  // Valid C++, but CIRGen cannot represent the calling convention yet. See
  // clang/test/CIR/CodeGen/calling-conv-nyi.c.
  addFile("/unsupported.cpp", R"cpp(
#warning ordinary diagnostic
int __attribute__((vectorcall)) callee(int);
int caller(int x) { return callee(x); }
)cpp");
  addFile("/invalid.cpp", "struct S { void f() {} int x = missing; };");
  addFile("/valid.cpp", "int f() { return 1; }");
  unsigned Runs = 0;
  auto Analyze = [&](const cir::CIRGenerator &, ASTContext &AST,
                     ClangTidyContext &Context) {
    ++Runs;
    EXPECT_EQ("valid.cpp", llvm::sys::path::filename(Context.getCurrentFile()));
    const SourceManager &SM = AST.getSourceManager();
    Context.diag("test-cir-check", SM.getLocForStartOfFile(SM.getMainFileID()),
                 "checked a valid module");
  };
  auto Errors =
      run({{"test-cir-check", Analyze}}, "-*,test-cir-check,clang-diagnostic-*",
          {"--serialize-diagnostics", Serialized.path().str()});
  EXPECT_EQ(1u, Runs);
  std::vector<std::string> Messages;
  for (const ClangTidyError &Error : Errors) {
    if (StringRef(Error.Message.Message).contains("CIR analysis incomplete"))
      EXPECT_EQ(ClangTidyError::Remark, Error.DiagLevel);
    Messages.push_back(Error.Message.Message);
  }
  EXPECT_THAT(
      Messages,
      testing::UnorderedElementsAre(
          "ordinary diagnostic", "checked a valid module",
          testing::HasSubstr("CIR analysis incomplete: ClangIR code gen"),
          testing::HasSubstr("undeclared identifier 'missing'")));
}

} // namespace
} // namespace clang::tidy
