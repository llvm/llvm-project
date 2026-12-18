//===- unittests/Interpreter/InterpreterTest.cpp --- Interpreter tests ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Unit tests for Clang's Interpreter library.
//
//===----------------------------------------------------------------------===//

#include "InterpreterTestFixture.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclGroup.h"
#include "clang/AST/Mangle.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/Interpreter/Interpreter.h"
#include "clang/Interpreter/Value.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Sema.h"

#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <set>

using namespace clang;

int Global = 42;
// JIT reports symbol not found on Windows without the visibility attribute.
REPL_EXTERNAL_VISIBILITY int getGlobal() { return Global; }
REPL_EXTERNAL_VISIBILITY void setGlobal(int val) { Global = val; }

namespace {

class InterpreterTest : public InterpreterTestBase {
  // TODO: Collect common variables and utility functions here
};

using Args = std::vector<const char *>;
static std::unique_ptr<Interpreter>
createInterpreter(const Args &ExtraArgs = {},
                  DiagnosticConsumer *Client = nullptr) {
  Args ClangArgs = {"-Xclang", "-emit-llvm-only"};
  llvm::append_range(ClangArgs, ExtraArgs);
  auto CB = clang::IncrementalCompilerBuilder();
  CB.SetCompilerArgs(ClangArgs);
  auto CI = cantFail(CB.CreateCpp());
  if (Client)
    CI->getDiagnostics().setClient(Client, /*ShouldOwnClient=*/false);
  return cantFail(clang::Interpreter::create(std::move(CI)));
}

static size_t DeclsSize(TranslationUnitDecl *PTUDecl) {
  return std::distance(PTUDecl->decls().begin(), PTUDecl->decls().end());
}

TEST_F(InterpreterTest, Sanity) {
  std::unique_ptr<Interpreter> Interp = createInterpreter();

  using PTU = PartialTranslationUnit;

  PTU &R1(cantFail(Interp->Parse("void g(); void g() {}")));
  EXPECT_EQ(2U, DeclsSize(R1.TUPart));

  PTU &R2(cantFail(Interp->Parse("int i;")));
  EXPECT_EQ(1U, DeclsSize(R2.TUPart));
}

static std::string DeclToString(Decl *D) {
  return llvm::cast<NamedDecl>(D)->getQualifiedNameAsString();
}

TEST_F(InterpreterTest, IncrementalInputTopLevelDecls) {
  std::unique_ptr<Interpreter> Interp = createInterpreter();
  auto R1 = Interp->Parse("int var1 = 42; int f() { return var1; }");
  // gtest doesn't expand into explicit bool conversions.
  EXPECT_TRUE(!!R1);
  auto R1DeclRange = R1->TUPart->decls();
  EXPECT_EQ(2U, DeclsSize(R1->TUPart));
  EXPECT_EQ("var1", DeclToString(*R1DeclRange.begin()));
  EXPECT_EQ("f", DeclToString(*(++R1DeclRange.begin())));

  auto R2 = Interp->Parse("int var2 = f();");
  EXPECT_TRUE(!!R2);
  auto R2DeclRange = R2->TUPart->decls();
  EXPECT_EQ(1U, DeclsSize(R2->TUPart));
  EXPECT_EQ("var2", DeclToString(*R2DeclRange.begin()));
}

TEST_F(InterpreterTest, Errors) {
  Args ExtraArgs = {"-Xclang", "-diagnostic-log-file", "-Xclang", "-"};

  // Create the diagnostic engine with unowned consumer.
  std::string DiagnosticOutput;
  llvm::raw_string_ostream DiagnosticsOS(DiagnosticOutput);
  DiagnosticOptions DiagOpts;
  auto DiagPrinter =
      std::make_unique<TextDiagnosticPrinter>(DiagnosticsOS, DiagOpts);

  auto Interp = createInterpreter(ExtraArgs, DiagPrinter.get());
  auto Err = Interp->Parse("intentional_error v1 = 42; ").takeError();
  using ::testing::HasSubstr;
  EXPECT_THAT(DiagnosticOutput,
              HasSubstr("error: unknown type name 'intentional_error'"));
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  auto RecoverErr = Interp->Parse("int var1 = 42;");
  EXPECT_TRUE(!!RecoverErr);

  Err = Interp->Parse("try { throw 1; } catch { 0; }").takeError();
  EXPECT_THAT(DiagnosticOutput, HasSubstr("error: expected '('"));
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  RecoverErr = Interp->Parse("var1 = 424;");
  EXPECT_TRUE(!!RecoverErr);
}

// Collect the diagnostics of an interpreter into a string.
struct CapturedDiagnostics {
  std::string Output;
  llvm::raw_string_ostream OS{Output};
  DiagnosticOptions Opts;
  TextDiagnosticPrinter Printer{OS, Opts};
};

// The error text of ParseAndExecute, or "" on success.
static std::string ParseAndExecuteError(Interpreter &Interp,
                                        llvm::StringRef Code) {
  return llvm::toString(Interp.ParseAndExecute(Code));
}

// A failed input drops the IR of the definitions before the error. A later
// input can define the same names again, and the JIT sees the new definitions.
TEST_F(InterpreterTest, FailedInputDropsCodeGen) {
  using ::testing::HasSubstr;
  using ::testing::Not;
  CapturedDiagnostics Diags;
  auto Interp = createInterpreter({}, &Diags.Printer);

  const char *Defs[] = {
      // A function.
      "int f() { return 1; }",
      // A global variable.
      "int gv = 1;",
      // An inline function that the input uses.
      "inline int inl() { return 1; } int useinl() { return inl(); }",
      // A class with a vtable.
      "struct V { virtual int k(); }; int V::k() { return 1; }",
      // A static local.
      "int sl() { static int s = 1; return s; }",
      // A string literal.
      "const char *str = \"s\";",
  };
  for (const char *Def : Defs) {
    std::string Failed = std::string(Def) + " int e = no_such_name;";
    auto Err = Interp->Parse(Failed).takeError();
    EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err))) << Def;
    EXPECT_THAT(Diags.Output, HasSubstr("undeclared identifier 'no_such_name'"))
        << Def;
    Diags.Output.clear();

    EXPECT_EQ("", ParseAndExecuteError(*Interp, Def));
    EXPECT_THAT(Diags.Output, Not(HasSubstr("error:"))) << Def;
  }

  Value V;
  cantFail(Interp->ParseAndExecute(
      "f() + gv + useinl() + V().k() + sl() + (str[0] == 's')", &V));
  EXPECT_EQ(6, V.getInt());

  // A definition after the error never reaches CodeGen.
  auto Err = Interp->Parse("int e = no_such_name; int after() { return 1; }")
                 .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));
  Diags.Output.clear();
  EXPECT_EQ("", ParseAndExecuteError(*Interp, "int after() { return 2; }"));
  EXPECT_THAT(Diags.Output, Not(HasSubstr("error:")));
}

// The initializers and statements of a failed input must not run later.
TEST_F(InterpreterTest, FailedInputDoesNotRun) {
  auto Interp = createInterpreter();
  cantFail(Interp->ParseAndExecute("void setGlobal(int);"));
  const int Before = getGlobal();

  auto Err =
      Interp->Parse("int side = (setGlobal(1), 0); int e = no_such_name;")
          .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));
  Err = Interp->Parse("setGlobal(2); no_such_name;").takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  cantFail(Interp->ParseAndExecute("int ok = 1;"));
  EXPECT_EQ(Before, getGlobal());
}

// A failed input can be the first user of a deferred definition from an
// earlier input. A later input must still get that definition.
TEST_F(InterpreterTest, FailedInputKeepsDeferredDecls) {
  auto Interp = createInterpreter();
  cantFail(Interp->ParseAndExecute("inline int seven() { return 7; }"));

  auto Err =
      Interp->Parse("int use = seven(); int e = no_such_name;").takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  Value V;
  cantFail(Interp->ParseAndExecute("seven()", &V));
  EXPECT_EQ(7, V.getInt());
}

// Undo after a failed input removes the last good input. The names of both
// inputs are then free again.
TEST_F(InterpreterTest, RedefineAfterUndoPastFailedInput) {
  using ::testing::HasSubstr;
  using ::testing::Not;
  CapturedDiagnostics Diags;
  auto Interp = createInterpreter({}, &Diags.Printer);

  cantFail(Interp->ParseAndExecute("int u = 1;"));
  auto Err = Interp->Parse("int u2 = 2; int e = no_such_name;").takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));
  Diags.Output.clear();
  cantFail(Interp->Undo());

  EXPECT_EQ("", ParseAndExecuteError(*Interp, "int u = 3; int u2 = 4;"));
  EXPECT_THAT(Diags.Output, Not(HasSubstr("error:")));
  Value V;
  cantFail(Interp->ParseAndExecute("u + u2", &V));
  EXPECT_EQ(7, V.getInt());
}

// An inline definition of a failed input must not stay behind as a deferred
// decl. A later input has no definition of the name.
TEST_F(InterpreterTest, FailedInputDropsDeferredDefinitions) {
  using ::testing::HasSubstr;
  auto Interp = createInterpreter();
  auto Err = Interp
                 ->Parse("inline int f() { return 1; }"
                         "int usef() { return f(); } int e = no_such_name;")
                 .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  // The JIT reports "Symbols not found: [ _Z1fv ]" on stderr.
  EXPECT_THAT(ParseAndExecuteError(*Interp, "int f(); int r = f();"),
              HasSubstr("Failed to materialize symbols"));
}

// An out-of-line definition of a failed input belongs to that input, also when
// its class comes from an earlier input.
TEST_F(InterpreterTest, FailedInputDropsOutOfLineDefinition) {
  using ::testing::HasSubstr;
  auto Interp = createInterpreter();
  cantFail(Interp->ParseAndExecute("struct A { static int f(); };"));
  auto Err =
      Interp->Parse("inline int A::f() { return 1; } int e = no_such_name;")
          .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  // The JIT reports "Symbols not found: [ _ZN1A1fEv ]" on stderr.
  EXPECT_THAT(ParseAndExecuteError(*Interp, "int r = A::f();"),
              HasSubstr("Failed to materialize symbols"));
}

// A failed input can emit the vtable of a class from an earlier input. The
// next input that defines the key function must emit the vtable again.
TEST_F(InterpreterTest, FailedInputForgetsEmittedVTable) {
  auto Interp = createInterpreter();
  cantFail(Interp->ParseAndExecute("struct V { virtual int k(); };"));
  // CodeGen reports the alias error after it emits the vtable.
  auto Err = Interp
                 ->Parse("int V::k() { return 1; }"
                         "extern \"C\" int no_target(); extern \"C\" int ali()"
                         " __attribute__((alias(\"no_target\")));")
                 .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  cantFail(Interp->ParseAndExecute("int V::k() { return 2; }"));
  Value V;
  cantFail(Interp->ParseAndExecute("V().k()", &V));
  EXPECT_EQ(2, V.getInt());
}

// CodeGen reports the alias error at the end of the unit, after Sema performed
// the instantiations of the input.
static const char *AliasError =
    "extern \"C\" int ali() __attribute__((alias(\"no_target\")));";

// The instantiations of a failed input must not reach a later module, also when
// their template comes from an earlier input.
TEST_F(InterpreterTest, FailedInputDropsInstantiations) {
  using ::testing::HasSubstr;
  CapturedDiagnostics Diags;
  auto Interp = createInterpreter({}, &Diags.Printer);
  cantFail(Interp->ParseAndExecute(
      "template <class T> inline int f() { return 7; }"
      "template <class T> struct C { virtual int k() { return 8; } };"));
  auto Err =
      Interp
          ->Parse(std::string("int g() { return f<int>() + C<int>().k(); }") +
                  AliasError)
          .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));
  Diags.Output.clear();

  Value V;
  cantFail(Interp->ParseAndExecute("f<int>() + C<int>().k()", &V));
  EXPECT_EQ(15, V.getInt());
  EXPECT_THAT(Diags.Output, ::testing::Not(HasSubstr("error:")));
}

// A member of a class template defined in a failed input is withdrawn. Its
// instantiation must go too.
TEST_F(InterpreterTest, FailedInputDropsInstantiatedMember) {
  using ::testing::HasSubstr;
  auto Interp = createInterpreter();
  cantFail(Interp->ParseAndExecute(
      "template <class T> struct A { static int f(); };"));
  auto Err =
      Interp
          ->Parse(std::string("template <class T> inline int A<T>::f() "
                              "{ return 1; } int g() { return A<int>::f(); }") +
                  AliasError)
          .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  // The JIT reports "Symbols not found: [ _ZN1AIiE1fEv ]" on stderr.
  EXPECT_THAT(ParseAndExecuteError(*Interp, "int r = A<int>::f();"),
              HasSubstr("Failed to materialize symbols"));
}

// Delayed template parsing is the default for MSVC targets. A late parsed
// template leaves tokens behind, also when the input fails.
TEST_F(InterpreterTest, FailedInputWithDelayedTemplateParsing) {
  auto Interp = createInterpreter({"-fdelayed-template-parsing"});
  cantFail(Interp->ParseAndExecute(
      "template <class T> inline int f() { return 7; }"));
  auto Err = Interp->Parse("int g() { return f<int>(); } int e = no_such_name;")
                 .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));

  Value V;
  cantFail(Interp->ParseAndExecute("f<int>()", &V));
  EXPECT_EQ(7, V.getInt());
}

// CodeGen must forget the mangled names of a failed input. A multiversion
// function looks up the earlier owner of its name.
TEST_F(InterpreterTest, FailedInputDropsManglings) {
  if (!llvm::Triple(llvm::sys::getProcessTriple()).isX86())
    GTEST_SKIP() << "The test uses x86 target attributes";
  auto Interp = createInterpreter();
  auto Err =
      Interp->Parse("int f() { return 1; } int e = no_such_name;").takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));
  cantFail(
      Interp->Parse("__attribute__((target(\"default\"))) int f() { return 1; }"
                    "__attribute__((target(\"avx2\"))) int f() { return 2; }"
                    "int r = f();"));
}

// CodeGen reports some errors only at the end of the unit. Such an input fails
// like any other, and the next input works.
TEST_F(InterpreterTest, ErrorFromCodeGenFailsTheInput) {
  if (llvm::Triple(llvm::sys::getProcessTriple()).isOSDarwin())
    GTEST_SKIP() << "Sema rejects aliases on Darwin";
  using ::testing::HasSubstr;
  CapturedDiagnostics Diags;
  auto Interp = createInterpreter({}, &Diags.Printer);

  auto Err = Interp
                 ->Parse("extern \"C\" int no_target(); extern \"C\" int ali()"
                         " __attribute__((alias(\"no_target\")));")
                 .takeError();
  EXPECT_EQ("Parsing failed.", llvm::toString(std::move(Err)));
  EXPECT_THAT(Diags.Output,
              HasSubstr("alias must point to a defined variable or function"));

  Value V;
  cantFail(Interp->ParseAndExecute("1 + 1", &V));
  EXPECT_EQ(2, V.getInt());
}

// Here we test whether the user can mix declarations and statements. The
// interpreter should be smart enough to recognize the declarations from the
// statements and wrap the latter into a declaration, producing valid code.

TEST_F(InterpreterTest, DeclsAndStatements) {
  Args ExtraArgs = {"-Xclang", "-diagnostic-log-file", "-Xclang", "-"};

  // Create the diagnostic engine with unowned consumer.
  std::string DiagnosticOutput;
  llvm::raw_string_ostream DiagnosticsOS(DiagnosticOutput);
  DiagnosticOptions DiagOpts;
  auto DiagPrinter =
      std::make_unique<TextDiagnosticPrinter>(DiagnosticsOS, DiagOpts);

  auto Interp = createInterpreter(ExtraArgs, DiagPrinter.get());
  auto R1 = Interp->Parse(
      "int var1 = 42; extern \"C\" int printf(const char*, ...);");
  // gtest doesn't expand into explicit bool conversions.
  EXPECT_TRUE(!!R1);

  auto *PTU1 = R1->TUPart;
  EXPECT_EQ(2U, DeclsSize(PTU1));

  auto R2 = Interp->Parse("var1++; printf(\"var1 value %d\\n\", var1);");
  EXPECT_TRUE(!!R2);
}

TEST_F(InterpreterTest, TranslationUnitRedeclChainAcrossManyPTUs) {
  std::unique_ptr<Interpreter> Interp = createInterpreter();

  // One partial translation unit per input, as an interop layer doing a
  // type-probe per lookup would produce.
  for (unsigned I = 0; I != 200; ++I)
    cantFail(Interp->Parse("using probe_" + std::to_string(I) + " = int;"));

  TranslationUnitDecl *TU = Interp->getASTContext().getTranslationUnitDecl();

  unsigned Nodes = 0, Decls = 0;
  for (auto *R : TU->redecls()) {
    ++Nodes;
    for (auto *D : cast<DeclContext>(R)->decls()) {
      ++Decls;
      // Walking up from the decl is what faults in a long-lived session.
      EXPECT_EQ(&D->getASTContext(), &Interp->getASTContext());
      if (auto *ND = dyn_cast<NamedDecl>(D))
        (void)ND->getQualifiedNameAsString();
    }
  }
  EXPECT_GT(Nodes, 1u);
  EXPECT_GT(Decls, 200u);
}

TEST_F(InterpreterTest, UndoLeavesDeclsInTranslationUnitChain) {
#ifdef __EMSCRIPTEN__
  GTEST_SKIP() << "Undo is not supported for Emscripten builds";
#endif
  std::unique_ptr<Interpreter> Interp = createInterpreter();

  cantFail(Interp->Parse("struct Kept {};"));
  cantFail(Interp->Parse("struct Withdrawn {};"));
  cantFail(Interp->Undo());

  // A partial translation unit gets its own TranslationUnitDecl, so collect
  // names across the whole redeclaration chain.
  std::set<std::string> Names;
  TranslationUnitDecl *TU = Interp->getASTContext().getTranslationUnitDecl();
  for (auto *R : TU->redecls())
    for (auto *D : cast<DeclContext>(R)->decls())
      if (auto *ND = dyn_cast<NamedDecl>(D))
        Names.insert(ND->getNameAsString());

  EXPECT_TRUE(Names.count("Kept"));
  // Undo withdrew this input, so its declaration should not still be reachable.
  EXPECT_FALSE(Names.count("Withdrawn"));
}

TEST_F(InterpreterTest, UndoCommand) {
// FIXME : This test doesn't current work for Emscripten builds.
// It should be possible to make it work.For details on how it fails and
// the current progress to enable this test see
// the following Github issue https: //
// github.com/llvm/llvm-project/issues/153461
#ifdef __EMSCRIPTEN__
  GTEST_SKIP() << "Test fails for Emscipten builds";
#endif
  Args ExtraArgs = {"-Xclang", "-diagnostic-log-file", "-Xclang", "-"};

  // Create the diagnostic engine with unowned consumer.
  std::string DiagnosticOutput;
  llvm::raw_string_ostream DiagnosticsOS(DiagnosticOutput);
  DiagnosticOptions DiagOpts;
  auto DiagPrinter =
      std::make_unique<TextDiagnosticPrinter>(DiagnosticsOS, DiagOpts);

  auto Interp = createInterpreter(ExtraArgs, DiagPrinter.get());

  // Fail to undo.
  auto Err1 = Interp->Undo();
  EXPECT_EQ("Operation failed. No input left to undo",
            llvm::toString(std::move(Err1)));
  auto Err2 = Interp->Parse("int foo = 42;");
  EXPECT_TRUE(!!Err2);
  auto Err3 = Interp->Undo(2);
  EXPECT_EQ("Operation failed. Wanted to undo 2 inputs, only have 1.",
            llvm::toString(std::move(Err3)));

  // Succeed to undo.
  auto Err4 = Interp->Parse("int x = 42;");
  EXPECT_TRUE(!!Err4);
  auto Err5 = Interp->Undo();
  EXPECT_FALSE(Err5);
  auto Err6 = Interp->Parse("int x = 24;");
  EXPECT_TRUE(!!Err6);
  auto Err7 = Interp->Parse("#define X 42");
  EXPECT_TRUE(!!Err7);
  auto Err8 = Interp->Undo();
  EXPECT_FALSE(Err8);
  auto Err9 = Interp->Parse("#define X 24");
  EXPECT_TRUE(!!Err9);

  // Undo input contains errors.
  auto Err10 = Interp->Parse("int y = ;");
  EXPECT_FALSE(!!Err10);
  EXPECT_EQ("Parsing failed.", llvm::toString(Err10.takeError()));
  auto Err11 = Interp->Parse("int y = 42;");
  EXPECT_TRUE(!!Err11);
  auto Err12 = Interp->Undo();
  EXPECT_FALSE(Err12);
}

static std::string MangleName(NamedDecl *ND) {
  ASTContext &C = ND->getASTContext();
  std::unique_ptr<MangleContext> MangleC(C.createMangleContext());
  std::string mangledName;
  llvm::raw_string_ostream RawStr(mangledName);
  MangleC->mangleName(ND, RawStr);
  return mangledName;
}

TEST_F(InterpreterTest, FindMangledNameSymbol) {
  std::unique_ptr<Interpreter> Interp = createInterpreter();

  auto &PTU(cantFail(Interp->Parse("int f(const char*) {return 0;}")));
  EXPECT_EQ(1U, DeclsSize(PTU.TUPart));
  auto R1DeclRange = PTU.TUPart->decls();

  NamedDecl *FD = cast<FunctionDecl>(*R1DeclRange.begin());
  // Lower the PTU
  if (llvm::Error Err = Interp->Execute(PTU)) {
    // We cannot execute on the platform.
    consumeError(std::move(Err));
    return;
  }

  std::string MangledName = MangleName(FD);
  auto Addr = Interp->getSymbolAddress(MangledName);
  EXPECT_FALSE(!Addr);
  EXPECT_NE(0U, Addr->getValue());
  GlobalDecl GD(FD);
  EXPECT_EQ(*Addr, cantFail(Interp->getSymbolAddress(GD)));
  cantFail(
      Interp->ParseAndExecute("extern \"C\" int printf(const char*,...);"));
  Addr = Interp->getSymbolAddress("printf");
  EXPECT_FALSE(!Addr);

  // FIXME: Re-enable when we investigate the way we handle dllimports on Win.
#ifndef _WIN32
  EXPECT_EQ(llvm::orc::ExecutorAddr::fromPtr(&printf), *Addr);
#endif // _WIN32
}

static Value AllocateObject(TypeDecl *TD, Interpreter &Interp) {
  std::string Name = TD->getQualifiedNameAsString();
  Value Addr;
  // FIXME: Consider providing an option in clang::Value to take ownership of
  // the memory created from the interpreter.
  // cantFail(Interp.ParseAndExecute("new " + Name + "()", &Addr));

  // The lifetime of the temporary is extended by the clang::Value.
  cantFail(Interp.ParseAndExecute(Name + "()", &Addr));
  return Addr;
}

static NamedDecl *LookupSingleName(Interpreter &Interp, const char *Name) {
  Sema &SemaRef = Interp.getCompilerInstance()->getSema();
  ASTContext &C = SemaRef.getASTContext();
  DeclarationName DeclName = &C.Idents.get(Name);
  LookupResult R(SemaRef, DeclName, SourceLocation(), Sema::LookupOrdinaryName);
  SemaRef.LookupName(R, SemaRef.TUScope);
  assert(!R.empty());
  return R.getFoundDecl();
}

TEST_F(InterpreterTest, InstantiateTemplate) {
  // FIXME: We cannot yet handle delayed template parsing. If we run with
  // -fdelayed-template-parsing we try adding the newly created decl to the
  // active PTU which causes an assert.
  std::vector<const char *> Args = {"-fno-delayed-template-parsing"};
  std::unique_ptr<Interpreter> Interp = createInterpreter(Args);

  llvm::cantFail(Interp->Parse("extern \"C\" int printf(const char*,...);"
                               "class A {};"
                               "struct B {"
                               "  template<typename T>"
                               "  static int callme(T) { return 42; }"
                               "};"));
  auto &PTU = llvm::cantFail(Interp->Parse("auto _t = &B::callme<A*>;"));
  auto PTUDeclRange = PTU.TUPart->decls();
  EXPECT_EQ(1, std::distance(PTUDeclRange.begin(), PTUDeclRange.end()));

  // Lower the PTU
  if (llvm::Error Err = Interp->Execute(PTU)) {
    // We cannot execute on the platform.
    consumeError(std::move(Err));
    return;
  }

  TypeDecl *TD = cast<TypeDecl>(LookupSingleName(*Interp, "A"));
  Value NewA = AllocateObject(TD, *Interp);

  // Find back the template specialization
  VarDecl *VD = static_cast<VarDecl *>(*PTUDeclRange.begin());
  UnaryOperator *UO = llvm::cast<UnaryOperator>(VD->getInit());
  NamedDecl *TmpltSpec = llvm::cast<DeclRefExpr>(UO->getSubExpr())->getDecl();

  std::string MangledName = MangleName(TmpltSpec);
  typedef int (*TemplateSpecFn)(void *);
  auto fn =
      cantFail(Interp->getSymbolAddress(MangledName)).toPtr<TemplateSpecFn>();
  EXPECT_EQ(42, fn(NewA.getPtr()));
}

TEST_F(InterpreterTest, Value) {
  std::vector<const char *> Args = {"-fno-sized-deallocation"};
  std::unique_ptr<Interpreter> Interp = createInterpreter(Args);

  Value V1;
  llvm::cantFail(Interp->ParseAndExecute("int x = 42;"));
  llvm::cantFail(Interp->ParseAndExecute("x", &V1));
  EXPECT_TRUE(V1.isValid());
  EXPECT_TRUE(V1.hasValue());
  EXPECT_EQ(V1.getInt(), 42);
  EXPECT_EQ(V1.convertTo<int>(), 42);
  EXPECT_TRUE(V1.getType()->isIntegerType());
  EXPECT_EQ(V1.getKind(), Value::K_Int);
  EXPECT_FALSE(V1.isManuallyAlloc());

  Value V1b;
  llvm::cantFail(Interp->ParseAndExecute("char c = 42;"));
  llvm::cantFail(Interp->ParseAndExecute("c", &V1b));
  EXPECT_TRUE(V1b.getKind() == Value::K_Char_S ||
              V1b.getKind() == Value::K_Char_U);

  Value V2;
  llvm::cantFail(Interp->ParseAndExecute("double y = 3.14;"));
  llvm::cantFail(Interp->ParseAndExecute("y", &V2));
  EXPECT_TRUE(V2.isValid());
  EXPECT_TRUE(V2.hasValue());
  EXPECT_EQ(V2.getDouble(), 3.14);
  EXPECT_EQ(V2.convertTo<double>(), 3.14);
  EXPECT_TRUE(V2.getType()->isFloatingType());
  EXPECT_EQ(V2.getKind(), Value::K_Double);
  EXPECT_FALSE(V2.isManuallyAlloc());

  Value V3;
  llvm::cantFail(Interp->ParseAndExecute(
      "struct S { int* p; S() { p = new int(42); } ~S() { delete p; }};"));
  llvm::cantFail(Interp->ParseAndExecute("S{}", &V3));
  EXPECT_TRUE(V3.isValid());
  EXPECT_TRUE(V3.hasValue());
  EXPECT_TRUE(V3.getType()->isRecordType());
  EXPECT_EQ(V3.getKind(), Value::K_PtrOrObj);
  EXPECT_TRUE(V3.isManuallyAlloc());

  Value V4;
  llvm::cantFail(Interp->ParseAndExecute("int getGlobal();"));
  llvm::cantFail(Interp->ParseAndExecute("void setGlobal(int);"));
  llvm::cantFail(Interp->ParseAndExecute("getGlobal()", &V4));
  EXPECT_EQ(V4.getInt(), 42);
  EXPECT_TRUE(V4.getType()->isIntegerType());

  Value V5;
  // Change the global from the compiled code.
  setGlobal(43);
  llvm::cantFail(Interp->ParseAndExecute("getGlobal()", &V5));
  EXPECT_EQ(V5.getInt(), 43);
  EXPECT_TRUE(V5.getType()->isIntegerType());

  // Change the global from the interpreted code.
  llvm::cantFail(Interp->ParseAndExecute("setGlobal(44);"));
  EXPECT_EQ(getGlobal(), 44);

  Value V6;
  llvm::cantFail(Interp->ParseAndExecute("void foo() {}"));
  llvm::cantFail(Interp->ParseAndExecute("foo()", &V6));
  EXPECT_TRUE(V6.isValid());
  EXPECT_FALSE(V6.hasValue());
  EXPECT_TRUE(V6.getType()->isVoidType());
  EXPECT_EQ(V6.getKind(), Value::K_Void);
  EXPECT_FALSE(V2.isManuallyAlloc());

  Value V7;
  llvm::cantFail(Interp->ParseAndExecute("foo", &V7));
  EXPECT_TRUE(V7.isValid());
  EXPECT_TRUE(V7.hasValue());
  EXPECT_TRUE(V7.getType()->isFunctionProtoType());
  EXPECT_EQ(V7.getKind(), Value::K_PtrOrObj);
  EXPECT_FALSE(V7.isManuallyAlloc());

  Value V8;
  llvm::cantFail(Interp->ParseAndExecute("struct SS{ void f() {} };"));
  llvm::cantFail(Interp->ParseAndExecute("&SS::f", &V8));
  EXPECT_TRUE(V8.isValid());
  EXPECT_TRUE(V8.hasValue());
  EXPECT_TRUE(V8.getType()->isMemberFunctionPointerType());
  EXPECT_EQ(V8.getKind(), Value::K_PtrOrObj);
  EXPECT_TRUE(V8.isManuallyAlloc());

  Value V9;
  llvm::cantFail(Interp->ParseAndExecute("struct A { virtual int f(); };"));
  llvm::cantFail(
      Interp->ParseAndExecute("struct B : A { int f() { return 42; }};"));
  llvm::cantFail(Interp->ParseAndExecute("int (B::*ptr)() = &B::f;"));
  llvm::cantFail(Interp->ParseAndExecute("ptr", &V9));
  EXPECT_TRUE(V9.isValid());
  EXPECT_TRUE(V9.hasValue());
  EXPECT_TRUE(V9.getType()->isMemberFunctionPointerType());
  EXPECT_EQ(V9.getKind(), Value::K_PtrOrObj);
  EXPECT_TRUE(V9.isManuallyAlloc());

  Value V10;
  llvm::cantFail(Interp->ParseAndExecute(
      "enum D : unsigned int {Zero = 0, One}; One", &V10));

  std::string prettyType;
  llvm::raw_string_ostream OSType(prettyType);
  V10.printType(OSType);
  EXPECT_STREQ(prettyType.c_str(), "D");

  // FIXME: We should print only the value or the constant not the type.
  std::string prettyData;
  llvm::raw_string_ostream OSData(prettyData);
  V10.printData(OSData);
  EXPECT_STREQ(prettyData.c_str(), "(One) : unsigned int 1");

  std::string prettyPrint;
  llvm::raw_string_ostream OSPrint(prettyPrint);
  V10.print(OSPrint);
  EXPECT_STREQ(prettyPrint.c_str(), "(D) (One) : unsigned int 1\n");
}

TEST_F(InterpreterTest, ValueOfVoidCallExecutesTheCall) {
  std::unique_ptr<Interpreter> Interp = createInterpreter();

  llvm::cantFail(
      Interp->ParseAndExecute("int calls = 0; void bump() { ++calls; }"));
  Value V;
  llvm::cantFail(Interp->ParseAndExecute("bump()", &V));
  EXPECT_TRUE(V.isValid());
  EXPECT_EQ(V.getKind(), Value::K_Void);

  Value Calls;
  llvm::cantFail(Interp->ParseAndExecute("calls", &Calls));
  EXPECT_EQ(Calls.getInt(), 1);
}

// Regression: Value::setRawBits's NBytes parameter must be interpreted as a
// byte count end-to-end. Before this was fixed, the parameter was named
// NBits and the memcpy divided by 8, so a caller passing sizeof(T) (the
// natural byte count) ended up copying only sizeof(T)/8 bytes -- leaving
// the upper bytes uninitialised. The only in-tree caller compensated by
// multiplying by 8, hiding the bug.
TEST_F(InterpreterTest, ValueSetRawBitsCopiesByteCount) {
  std::vector<const char *> Args;
  std::unique_ptr<Interpreter> Interp = createInterpreter(Args);

  // Explicit byte count: writing sizeof(long long) bytes must round-trip
  // every byte. Pre-fix this copied 1 byte (8 / 8) and left the upper 7
  // bytes stale.
  Value V;
  llvm::cantFail(Interp->ParseAndExecute("long long x = 0; x", &V));
  ASSERT_EQ(V.getKind(), Value::K_LongLong);
  long long Src = 0x0123456789ABCDEFLL;
  V.setRawBits(&Src, sizeof(Src));
  EXPECT_EQ(V.getLongLong(), Src);

  // Default NBytes argument copies sizeof(Storage). Pre-fix this copied
  // sizeof(Storage) / 8 bytes, dropping the high half of an 8-byte payload.
  Value V2;
  llvm::cantFail(Interp->ParseAndExecute("long long y = 0; y", &V2));
  ASSERT_EQ(V2.getKind(), Value::K_LongLong);
  unsigned char Buf[sizeof(long double)] = {};
  std::memcpy(Buf, &Src, sizeof(Src));
  V2.setRawBits(Buf);
  EXPECT_EQ(V2.getLongLong(), Src);
}

// Regression: Value's move ctor and move-assign must transfer ownership of
// the manually-allocated storage without changing the storage refcount.
// Earlier the move ctor called Release() on the just-moved-into storage,
// double-releasing on the next read.
TEST_F(InterpreterTest, ValueMoveSemantics) {
  // FIXME: Emscripten cannot resolve MoveT's destructor symbol
  // `_ZN5MoveTD2Ev` from the incrementally loaded Wasm side module.
#ifdef __EMSCRIPTEN__
  GTEST_SKIP() << "Unresolved destructor symbol: _ZN5MoveTD2Ev";
#endif
  std::vector<const char *> Args = {"-fno-sized-deallocation"};
  std::unique_ptr<Interpreter> Interp = createInterpreter(Args);

  llvm::cantFail(
      Interp->ParseAndExecute("struct MoveT { int v = 7; ~MoveT() {} };"));

  // Move-construct: source becomes empty, destination owns the storage.
  Value Src;
  llvm::cantFail(Interp->ParseAndExecute("MoveT{}", &Src));
  ASSERT_EQ(Src.getKind(), Value::K_PtrOrObj);
  ASSERT_TRUE(Src.isManuallyAlloc());
  void *Payload = Src.getPtr();

  Value Moved(std::move(Src));
  EXPECT_EQ(Moved.getKind(), Value::K_PtrOrObj);
  EXPECT_TRUE(Moved.isManuallyAlloc());
  EXPECT_EQ(Moved.getPtr(), Payload);
  EXPECT_EQ(Src.getKind(), Value::K_Unspecified);
  EXPECT_FALSE(Src.isManuallyAlloc());

  // Move-assign over a populated Value: previous storage released, new
  // storage adopted with refcount unchanged.
  Value Other;
  llvm::cantFail(Interp->ParseAndExecute("MoveT{}", &Other));
  Other = std::move(Moved);
  EXPECT_EQ(Other.getKind(), Value::K_PtrOrObj);
  EXPECT_EQ(Other.getPtr(), Payload);
  EXPECT_EQ(Moved.getKind(), Value::K_Unspecified);

  // Copy-construct still works (Retain bumps refcount; both share storage).
  Value Copy(Other);
  EXPECT_EQ(Copy.getKind(), Value::K_PtrOrObj);
  EXPECT_EQ(Copy.getPtr(), Payload);
  EXPECT_EQ(Other.getPtr(), Payload);

  // Force destruction order Copy -> Other -> Interp inside the test body so
  // any latent corruption from a buggy move surfaces here. Pre-fix the move
  // ctor leaves Other holding a dangling pointer; the subsequent Release in
  // ~Copy / ~Other reads or asserts on freed memory. Without explicit
  // teardown the abort happened during global cleanup, after gtest already
  // recorded the test as OK.
  Copy.clear();
  Other.clear();
  Interp.reset();
}

TEST_F(InterpreterTest, SetOptLevel) {
  std::unique_ptr<Interpreter> Interp = createInterpreter();

  // -O0 emits functions with the 'optnone' attribute.
  auto &PTU0 = cantFail(Interp->Parse("extern \"C\" int f0() { return 0; }"));
  llvm::Function *F0 = PTU0.TheModule->getFunction("f0");
  ASSERT_NE(F0, nullptr);
  EXPECT_TRUE(F0->hasFnAttribute(llvm::Attribute::OptimizeNone));

  // A change only takes effect on the next parsed module.
  Interp->setOptLevel(2);

  auto &PTU1 = cantFail(Interp->Parse("extern \"C\" int f1() { return 1; }"));
  llvm::Function *F1 = PTU1.TheModule->getFunction("f1");
  ASSERT_NE(F1, nullptr);
  EXPECT_FALSE(F1->hasFnAttribute(llvm::Attribute::OptimizeNone));
  EXPECT_FALSE(F1->hasFnAttribute(llvm::Attribute::NoInline));

  // -Oz is level 2, size 2.
  Interp->setOptLevel(2, 2);

  auto &PTU2 = cantFail(Interp->Parse("extern \"C\" int f2() { return 2; }"));
  llvm::Function *F2 = PTU2.TheModule->getFunction("f2");
  ASSERT_NE(F2, nullptr);
  EXPECT_TRUE(F2->hasFnAttribute(llvm::Attribute::OptimizeForSize));
  EXPECT_TRUE(F2->hasFnAttribute(llvm::Attribute::MinSize));
}

TEST_F(InterpreterTest, PragmaOptimizeLevel) {
  std::unique_ptr<Interpreter> Interp = createInterpreter();

  auto HasAttr = [](PartialTranslationUnit &PTU, const char *Name,
                    llvm::Attribute::AttrKind Kind) {
    llvm::Function *F = PTU.TheModule->getFunction(Name);
    EXPECT_NE(F, nullptr);
    return F && F->hasFnAttribute(Kind);
  };

  // Default -O0: 'optnone' present.
  auto &PTU0 = cantFail(Interp->Parse("extern \"C\" int f0() { return 0; }"));
  EXPECT_TRUE(HasAttr(PTU0, "f0", llvm::Attribute::OptimizeNone));

  // The pragma applies to the code that follows it; f1 is emitted at -O2.
  auto &PTU1 = cantFail(Interp->Parse("#pragma clang repl optimize(O2)\n"
                                      "extern \"C\" int f1() { return 1; }"));
  EXPECT_FALSE(HasAttr(PTU1, "f1", llvm::Attribute::OptimizeNone));
  EXPECT_FALSE(HasAttr(PTU1, "f1", llvm::Attribute::NoInline));

  // The level is sticky across inputs.
  auto &PTU2 = cantFail(Interp->Parse("extern \"C\" int f2() { return 2; }"));
  EXPECT_FALSE(HasAttr(PTU2, "f2", llvm::Attribute::OptimizeNone));

  // -Os sets 'optsize' only; -Oz additionally sets 'minsize'.
  auto &PTU3 = cantFail(Interp->Parse("#pragma clang repl optimize(Os)\n"
                                      "extern \"C\" int f3() { return 3; }"));
  EXPECT_TRUE(HasAttr(PTU3, "f3", llvm::Attribute::OptimizeForSize));
  EXPECT_FALSE(HasAttr(PTU3, "f3", llvm::Attribute::MinSize));

  auto &PTU4 = cantFail(Interp->Parse("#pragma clang repl optimize(Oz)\n"
                                      "extern \"C\" int f4() { return 4; }"));
  EXPECT_TRUE(HasAttr(PTU4, "f4", llvm::Attribute::MinSize));

  // A lower level can be selected again, not just a higher one.
  auto &PTU5 = cantFail(Interp->Parse("#pragma clang repl optimize(O0)\n"
                                      "extern \"C\" int f5() { return 5; }"));
  EXPECT_TRUE(HasAttr(PTU5, "f5", llvm::Attribute::OptimizeNone));
  EXPECT_FALSE(HasAttr(PTU5, "f5", llvm::Attribute::OptimizeForSize));

  // Code parsed ahead of the pragma stays in the module of its input.
  auto &PTU6 = cantFail(Interp->Parse("extern \"C\" int f6() { return 6; }\n"
                                      "extern \"C\" int f7() { return 7; }\n"
                                      "#pragma clang repl optimize(O2)\n"));
  EXPECT_TRUE(HasAttr(PTU6, "f6", llvm::Attribute::OptimizeNone));
}

TEST_F(InterpreterTest, TranslationUnit_CanonicalDecl) {
  std::vector<const char *> Args;
  std::unique_ptr<Interpreter> Interp = createInterpreter(Args);

  Sema &sema = Interp->getCompilerInstance()->getSema();

  llvm::cantFail(Interp->ParseAndExecute("int x = 42;"));

  TranslationUnitDecl *TU =
      sema.getASTContext().getTranslationUnitDecl()->getCanonicalDecl();

  llvm::cantFail(Interp->ParseAndExecute("long y = 84;"));

  EXPECT_EQ(TU,
            sema.getASTContext().getTranslationUnitDecl()->getCanonicalDecl());

  llvm::cantFail(Interp->ParseAndExecute("char z = 'z';"));

  EXPECT_EQ(TU,
            sema.getASTContext().getTranslationUnitDecl()->getCanonicalDecl());
}

TEST_F(InterpreterTest, EmscriptenExceptionHandling) {
#ifndef __EMSCRIPTEN__
  GTEST_SKIP() << "This test only applies to Emscripten builds.";
#endif

  using Args = std::vector<const char *>;
  Args ExtraArgs = {"-std=c++23", "-v", "-fwasm-exceptions", "-mllvm",
                    "-wasm-enable-sjlj"};

  std::unique_ptr<Interpreter> Interp = createInterpreter(ExtraArgs);

  llvm::cantFail(
      Interp->ParseAndExecute("try { throw 1; } catch (...) { 0; }"));
}

TEST_F(InterpreterTest, BadLLVMArgs) {
  auto CB = clang::IncrementalCompilerBuilder();
  CB.SetCompilerArgs({"-mllvm", "-clang-repl-unknown-option"});
  auto Interp = Interpreter::create(cantFail(CB.CreateCpp()));
  ASSERT_FALSE(!!Interp);
  EXPECT_THAT(
      llvm::toString(Interp.takeError()),
      testing::HasSubstr(
          "Unknown command line argument '-clang-repl-unknown-option'"));
}

} // end anonymous namespace
