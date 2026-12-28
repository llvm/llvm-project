//===- UncheckedExpectedAccessModelTest.cpp -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/FlowSensitive/Models/UncheckedExpectedAccessModel.h"
#include "MockHeaders.h"
#include "TestingSupport.h"
#include "clang/AST/ASTContext.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Frontend/TextDiagnostic.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <string>
#include <utility>
#include <vector>

namespace clang::dataflow::test {

using ::testing::ContainerEq;

/// Replaces all occurrences of `Pattern` in `S` with `Replacement`.
static void ReplaceAllOccurrences(std::string &S, const std::string &Pattern,
                                  const std::string &Replacement) {
  size_t Pos = 0;
  while (true) {
    Pos = S.find(Pattern, Pos);
    if (Pos == std::string::npos)
      break;
    S.replace(Pos, Pattern.size(), Replacement);
  }
}

struct ExpectedTypeIdentifier {
  std::string NamespaceName;
};

static raw_ostream &operator<<(raw_ostream &OS,
                               const ExpectedTypeIdentifier &TypeId) {
  OS << TypeId.NamespaceName << "::expected";
  return OS;
}

class UncheckedExpectedAccessTest
    : public ::testing::TestWithParam<ExpectedTypeIdentifier> {
protected:
  // Check that after running the analysis on SourceCode, it produces the
  // expected diagnostics according to [[unsafe]] annotations.
  // - No annotations => no diagnostics.
  // - Given "// [[unsafe]]" annotations on a line, we expect a diagnostic for
  //   an unchecked value access on that line.
  // - Given "// [[unsafe:error]]" annotations on a line, we expect a diagnostic
  //   for an unchecked error access on that line.
  void ExpectDiagnosticsFor(std::string SourceCode) {
    // The mocks of `tl::expected` and `bsl::expected` are usable since C++17,
    // and `std::expected` since C++23.
    if (GetParam().NamespaceName != "std")
      ExpectDiagnosticsFor(SourceCode, "-std=c++17");
    ExpectDiagnosticsFor(SourceCode, "-std=c++23");
  }

  void ExpectDiagnosticsFor(std::string SourceCode, const char *CxxMode) {
    ReplaceAllOccurrences(SourceCode, "$ns", GetParam().NamespaceName);

    auto Headers = getMockHeaders();
    Headers.emplace_back("unchecked_expected_access_test.h", R"(
      #include "bsl_expected.h"
      #include "std_expected.h"
      #include "std_utility.h"
      #include "tl_expected.h"

      template <typename T>
      T Make();
    )");
    std::vector<UncheckedExpectedAccessDiagnostic> Diagnostics;
    llvm::Error Error = checkDataflow<UncheckedExpectedAccessModel>(
        AnalysisInputs<UncheckedExpectedAccessModel>(
            SourceCode, ast_matchers::hasName("target"),
            [](ASTContext &Ctx, Environment &Env) {
              return UncheckedExpectedAccessModel(Ctx, Env);
            })
            .withDiagnosisCallbacks(
                {/*Before=*/[&Diagnostics,
                             Diagnoser = UncheckedExpectedAccessDiagnoser()](
                                ASTContext &Ctx, const CFGElement &Elt,
                                const TransferStateForDiagnostics<NoopLattice>
                                    &State) mutable {
                   auto EltDiagnostics = Diagnoser(Elt, Ctx, State);
                   llvm::move(EltDiagnostics, std::back_inserter(Diagnostics));
                 },
                 /*After=*/nullptr})
            .withASTBuildArgs(
                {"-fsyntax-only", CxxMode, "-Wno-undefined-inline"})
            .withASTBuildVirtualMappedFiles(
                tooling::FileContentMappings(Headers.begin(), Headers.end())),
        /*VerifyResults=*/[&Diagnostics,
                           TypeName = GetParam().NamespaceName + "::expected"](
                              const llvm::DenseMap<unsigned, std::string>
                                  &Annotations,
                              const AnalysisOutputs &AO) {
          llvm::DenseSet<unsigned> AnnotationLines;
          for (const auto &[Line, _] : Annotations)
            AnnotationLines.insert(Line);
          auto &SrcMgr = AO.ASTCtx.getSourceManager();
          llvm::DenseSet<unsigned> DiagnosticLines;
          for (const UncheckedExpectedAccessDiagnostic &Diag : Diagnostics) {
            unsigned Line = SrcMgr.getPresumedLineNumber(Diag.Loc);
            DiagnosticLines.insert(Line);
            auto It = Annotations.find(Line);
            if (It == Annotations.end()) {
              DiagnosticOptions DiagOpts;
              TextDiagnostic TD(llvm::errs(), AO.ASTCtx.getLangOpts(),
                                DiagOpts);
              TD.emitDiagnostic(FullSourceLoc(Diag.Loc, SrcMgr),
                                DiagnosticsEngine::Error,
                                "unexpected diagnostic", {}, {});
            } else {
              UncheckedExpectedAccessKind ExpectedKind =
                  It->second == "unsafe:error"
                      ? UncheckedExpectedAccessKind::Error
                      : UncheckedExpectedAccessKind::Value;
              EXPECT_EQ(Diag.Kind, ExpectedKind) << "on line " << Line;
              EXPECT_EQ(Diag.TypeName, TypeName) << "on line " << Line;
            }
          }

          EXPECT_THAT(DiagnosticLines, ContainerEq(AnnotationLines));
        });
    if (Error)
      FAIL() << llvm::toString(std::move(Error));
  }
};

INSTANTIATE_TEST_SUITE_P(
    UncheckedExpectedUseTestInst, UncheckedExpectedAccessTest,
    ::testing::Values(ExpectedTypeIdentifier{"std"},
                      ExpectedTypeIdentifier{"tl"},
                      ExpectedTypeIdentifier{"bsl"}),
    [](const ::testing::TestParamInfo<ExpectedTypeIdentifier> &Info) {
      return Info.param.NamespaceName;
    });

// Verifies that similarly-named types are ignored.
TEST_P(UncheckedExpectedAccessTest, NonTrackedExpectedType) {
  ExpectDiagnosticsFor(
      R"(
    namespace other {
    namespace $ns {
    template <typename T, typename E>
    struct expected {
      T value();
      E error();
    };
    }

    void target($ns::expected<int, int> e) {
      e.value();
      e.error();
    }
    }
  )");
}

// Verifies that internal base classes of `bsl::expected` and similarly-named
// classes are ignored.
TEST_P(UncheckedExpectedAccessTest, NonTrackedBslExpectedBase) {
  if (GetParam().NamespaceName != "bsl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    namespace bsl {
    struct Other : Expected_Base<int, int> {};
    }

    namespace other {
    template <typename T, typename E>
    struct Expected_Base {
      T value();
      E error();
    };
    template <typename T, typename E>
    struct expected : Expected_Base<T, E> {};
    }

    void target(bsl::Expected_Base<int, int> &base, bsl::Other &o,
                other::expected<int, int> &e) {
      base.value();
      *base;
      base.error();
      o.value();
      e.value();
      e.error();
    }
  )");
}

// Classes derived from an expected are deliberately not analyzed.
TEST_P(UncheckedExpectedAccessTest, DerivedClassIsNotAnalyzed) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct Derived : $ns::expected<int, int> {};

    void target(Derived d) {
      d.value();
      *d;
      d.error();
    }
  )");

  // The framework has no storage locations for these objects.
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct Foo {
      void foo() const {}
    };

    struct Derived : $ns::expected<Foo, int> {};

    void target(Derived (&arr)[2], int i) {
      Make<Derived &>().value();
      *Make<Derived &>();
      Make<Derived &>()->foo();
      Make<Derived &>().error();
      Make<Derived *>()->value();
      arr[i].value();
      *arr[i];
      arr[i]->foo();
      arr[i].error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, TypeAlias) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using MyExpected = $ns::expected<int, int>;
    typedef $ns::expected<int, int> MyExpectedTypedef;
    template <typename T>
    using MyExpectedT = $ns::expected<T, int>;

    void target(MyExpected e1, MyExpectedTypedef e2, MyExpectedT<int> e3) {
      e1.value(); // [[unsafe]]
      *e2; // [[unsafe]]
      e3.error(); // [[unsafe:error]]
      if (e1)
        e1.value();
      if (e2.has_value())
        *e2;
      if (!e3)
        e3.error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EmptyFunctionBody) {
  ExpectDiagnosticsFor(R"(
    void target() {
      (void)0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapUsingValueNoCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      e.value(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target(const $ns::expected<int, int> &e) {
      e.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapUsingOperatorStarNoCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target(const $ns::expected<int, int> &e) {
      *e; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapUsingOperatorArrowNoCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct Foo {
      void foo() const {}
    };

    void target($ns::expected<Foo, int> e) {
      e->foo(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct Foo {
      void foo() const {}
    };

    void target(const $ns::expected<Foo, int> &e) {
      e->foo(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapFunctionCallResultNoCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      auto e = Make<$ns::expected<int, int>>();
      e.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapVoidUsingValueNoCheck) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      e.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapInElseBranch) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (e.has_value()) {
      } else {
        e.value(); // [[unsafe]]
      }
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapInNegatedCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (!e) {
        *e; // [[unsafe]]
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return !e ? //
             *e : 0; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, HasValueCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct Foo {
      void foo() const {}
    };

    void target($ns::expected<Foo, int> e) {
      if (e.has_value()) {
        e.value();
        *e;
        e->foo();
      }
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, OperatorBoolCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (e) {
        e.value();
        *e;
      }
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, CheckedAfterEarlyReturn) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (!e)
        return;
      e.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (!e.has_value())
        return 0;
      return *e;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, CheckedInTernary) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return e ? *e : 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return e.has_value() ? e.value() : 0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ValueOrIsNotAnAccess) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      e.value_or(0);
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapErrorNoCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      e.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target(const $ns::expected<int, int> &e) {
      e.error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapErrorOfFunctionCallResultNoCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      auto e = Make<$ns::expected<int, int>>();
      e.error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapVoidErrorNoCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      e.error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnwrapErrorWhenHoldingValue) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (e) {
        e.error(); // [[unsafe:error]]
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (e.has_value()) {
        e.error(); // [[unsafe:error]]
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (!e)
        return;
      e.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return e ? //
             e.error() : 0; // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ErrorCheck) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (!e) {
        e.error();
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (!e.has_value()) {
        e.error();
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (e) {
      } else {
        e.error();
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      if (!e)
        e.error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ErrorCheckedAfterEarlyReturn) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      return e.error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ErrorCheckedInTernary) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return e ? 0 : e.error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ValueAndErrorChecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (e) {
        *e;
      } else {
        e.error();
      }
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ErrorOrIsNotAnAccess) {
  // `tl::expected` has no `error_or()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      e.error_or(0);
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, UnexpectedErrorIsNotAnAccess) {
  // `tl::unexpected` names its accessor `value()`.
  if (GetParam().NamespaceName == "tl") {
    ExpectDiagnosticsFor(R"(
      #include "unchecked_expected_access_test.h"

      void target() {
        $ns::unexpected<int> u(1);
        u.value();
      }
    )");
    return;
  }

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::unexpected<int> u(1);
      u.error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EqualToExpected) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a == b && b)
        return *a;
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a == b && !b)
        return a.error();
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a == b) {
        if (b)
          return *a;
      }
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a != b)
        return 0;
      if (b)
        return *a;
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<long, int> b) {
      if (a == b && b)
        return *a;
      return 0;
    }
  )");

  // `expected<void, E>` objects that both hold a value are equal.
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> a, $ns::expected<void, int> b) {
      if (a != b && a)
        b.error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EqualToExpectedUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a == b)
        return *a; // [[unsafe]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a != b && b)
        return *a; // [[unsafe]]
      return 0;
    }
  )");

  // Unequal expecteds may both hold values that differ.
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a != b && a)
        b.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (a == b || b)
        return *a; // [[unsafe]]
      return 0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EqualToValue) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e == 5)
        return *e;
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (5 == e)
        return e.value();
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e != 5)
        return 0;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (5 != e)
        return 0;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    long target($ns::expected<long, int> e, int v) {
      if (e == v)
        return *e;
      return 0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EqualToValueUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e != 5)
        return *e; // [[unsafe]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (5 != e)
        return *e; // [[unsafe]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e == 5)
        return 0;
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (5 == e)
        return 0;
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e == 5)
        return e.error(); // [[unsafe:error]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e != 5)
        return e.error(); // [[unsafe:error]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e, bool cond) {
      if (e == 5 || cond)
        return *e; // [[unsafe]]
      return 0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EqualToUnexpected) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e == $ns::unexpected(1))
        return e.error();
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if ($ns::unexpected(1) == e)
        return e.error();
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e != $ns::unexpected(1))
        return 0;
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if ($ns::unexpected(1) != e)
        return 0;
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      if (e == $ns::unexpected(1))
        e.error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EqualToUnexpectedUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e == $ns::unexpected(1))
        return *e; // [[unsafe]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if ($ns::unexpected(1) == e)
        return *e; // [[unsafe]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e != $ns::unexpected(1))
        return e.error(); // [[unsafe:error]]
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e == $ns::unexpected(1))
        return 0;
      return e.error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EqualToUnexpectedUncheckedVoidValue) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      if (e == $ns::unexpected(1))
        e.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, Emplace) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      e.emplace(1);
      e.value();
      *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct Foo {
      void foo() const {}
    };

    void target($ns::expected<Foo, int> e) {
      e.emplace();
      e->foo();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (!e)
        e.emplace(0);
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> *p) {
      p->emplace(1);
      return **p;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EmplaceVoid) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      e.emplace();
      e.value();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, EmplaceUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      e.emplace(1);
      e.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      a.emplace(1);
      return *b; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e, bool cond) {
      if (cond)
        e.emplace(1);
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      e.emplace();
      e.error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, Construct) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e{};
      return e.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e(5);
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e = 5;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct Foo {
      void foo() const {}
    };

    void target() {
      $ns::expected<Foo, int> e($ns::in_place);
      e->foo();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      return $ns::expected<int, int>(5).value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e($ns::unexpected(1));
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      const $ns::unexpected<int> u(1);
      $ns::expected<int, int> e(u);
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e = $ns::unexpected(1);
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e($ns::unexpect, 1);
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<void, int> e($ns::unexpect, 1);
      e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<long, int> b) {
      if (!b)
        return 0;
      $ns::expected<int, int> a(b);
      return *a;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> b) {
      if (!b)
        return 0;
      auto a = b;
      return *a;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> b) {
      if (!b)
        return 0;
      auto a = std::move(b);
      return *a;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructVoid) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<void, int> e;
      e.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<void, int> e($ns::in_place);
      e.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<void, int> e($ns::unexpect, 1);
      e.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructFromMakeUnexpected) {
  // `make_unexpected` is only provided by `tl`.
  if (GetParam().NamespaceName != "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e = $ns::make_unexpected(1);
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e($ns::make_unexpected(1));
      return *e; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e;
      return e.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<void, int> e;
      e.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e(5);
      return e.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e($ns::unexpected(1));
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e($ns::unexpect, 1);
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<long, int> b) {
      $ns::expected<int, int> a(b);
      return *a; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> b) {
      auto a = b;
      return *a; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructNested) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<int, int> inner($ns::unexpect, 1);
      $ns::expected<$ns::expected<int, int>, int> outer(inner);
      outer.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<$ns::expected<int, int>, int> outer(
          $ns::expected<int, int>($ns::unexpect, 1));
      outer.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> inner) {
      $ns::expected<$ns::expected<int, int>, int> outer(inner);
      outer.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<$ns::expected<long, int>, int> b) {
      if (!b)
        return;
      $ns::expected<$ns::expected<int, int>, int> a(b);
      a.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct FromExpected {
      FromExpected($ns::expected<int, int>);
    };

    void target($ns::expected<int, int> b) {
      $ns::expected<FromExpected, int> a(b);
      a.value();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructNestedUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<int, int> inner($ns::unexpect, 1);
      $ns::expected<$ns::expected<int, int>, int> outer(inner);
      outer.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<$ns::expected<long, int>, int> b) {
      $ns::expected<$ns::expected<int, int>, int> a(b);
      a.value(); // [[unsafe]]
    }
  )");
}

// `std::expected<bool, E>` is built from another `std::expected` by the
// converting constructor, not from the value `bool(e)`.
TEST_P(UncheckedExpectedAccessTest, ConstructBoolFromExpected) {
  // `tl::expected<bool, E>` is built from `bool(e)`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> src) {
      if (!src)
        return;
      $ns::expected<bool, long> dst(src);
      *dst;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> src) {
      if (!src)
        return;
      $ns::expected<bool, long> dst(std::move(src));
      *dst;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> src) {
      $ns::expected<bool, long> dst;
      if (!src)
        return;
      dst = src;
      *dst;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructBoolFromExpectedUnchecked) {
  // `tl::expected<bool, E>` is built from `bool(e)`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> src) {
      $ns::expected<bool, long> dst(src);
      *dst; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<int, int> src($ns::unexpect, 1);
      $ns::expected<bool, long> dst(src);
      dst.value(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> src) {
      $ns::expected<bool, long> dst;
      dst = src;
      *dst; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructVoidFromExpected) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> src) {
      if (!src)
        return;
      $ns::expected<void, long> dst(src);
      dst.value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> src) {
      if (!src)
        return;
      $ns::expected<void, long> dst(std::move(src));
      dst.value();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructVoidFromExpectedUnchecked) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> src) {
      $ns::expected<void, long> dst(src);
      dst.value(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      $ns::expected<void, int> src($ns::unexpect, 1);
      $ns::expected<void, long> dst(src);
      dst.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructWithAllocator) {
  // Only `bsl::expected` is allocator-aware.
  if (GetParam().NamespaceName != "bsl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target() {
      bsl::expected<bsl::string, int> e1("x");
      e1.value();
      e1->size();
      e1.error(); // [[unsafe:error]]
      bsl::expected<int, bsl::string> e2(bsl::unexpect, "x");
      e2.error();
      *e2; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(bsl::allocator<> a) {
      Expected e1(bsl::allocator_arg, a);
      *e1;
      e1.error(); // [[unsafe:error]]
      Expected e2(bsl::allocator_arg, a, "x");
      *e2;
      e2.error(); // [[unsafe:error]]
      Expected e3(bsl::allocator_arg, a, bsl::in_place, "x");
      *e3;
      e3.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(bsl::allocator<> a) {
      Expected e1(bsl::allocator_arg, a, bsl::unexpect, "x");
      e1.error();
      *e1; // [[unsafe]]
      const bsl::unexpected<bsl::string> u("x");
      Expected e2(bsl::allocator_arg, a, u);
      e2.error();
      *e2; // [[unsafe]]
      Expected e3(bsl::allocator_arg, a, bsl::unexpected<bsl::string>("x"));
      e3.error();
      *e3; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(bsl::allocator<> a) {
      bsl::expected<void, bsl::string> e1(bsl::allocator_arg, a);
      e1.value();
      bsl::expected<void, bsl::string> e2(bsl::allocator_arg, a, bsl::unexpect, "x");
      e2.error();
      e2.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructWithAllocatorFromExpected) {
  // Only `bsl::expected` is allocator-aware.
  if (GetParam().NamespaceName != "bsl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(Expected src, bsl::allocator<> a) {
      Expected dst(bsl::allocator_arg, a, src);
      *dst; // [[unsafe]]
      dst.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(Expected src, bsl::allocator<> a) {
      if (src) {
        Expected dst(bsl::allocator_arg, a, src);
        *dst;
      } else {
        Expected dst(bsl::allocator_arg, a, src);
        dst.error();
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(Expected src, bsl::allocator<> a) {
      Expected dst(bsl::allocator_arg, a, std::move(src));
      *dst; // [[unsafe]]
      dst.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(Expected src, bsl::allocator<> a) {
      if (src) {
        Expected dst(bsl::allocator_arg, a, std::move(src));
        *dst;
      } else {
        Expected dst(bsl::allocator_arg, a, std::move(src));
        dst.error();
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(bsl::expected<const char *, const char *> src, bsl::allocator<> a) {
      Expected dst(bsl::allocator_arg, a, src);
      *dst; // [[unsafe]]
      dst.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(bsl::expected<const char *, const char *> src, bsl::allocator<> a) {
      if (src) {
        Expected dst(bsl::allocator_arg, a, src);
        *dst;
      } else {
        Expected dst(bsl::allocator_arg, a, src);
        dst.error();
      }
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(bsl::expected<const char *, const char *> src, bsl::allocator<> a) {
      Expected dst(bsl::allocator_arg, a, std::move(src));
      *dst; // [[unsafe]]
      dst.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    using Expected = bsl::expected<bsl::string, bsl::string>;

    void target(bsl::expected<const char *, const char *> src, bsl::allocator<> a) {
      if (src) {
        Expected dst(bsl::allocator_arg, a, std::move(src));
        *dst;
      } else {
        Expected dst(bsl::allocator_arg, a, std::move(src));
        dst.error();
      }
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, MakeUnexpectedError) {
  // `make_unexpected_error` is only provided by `bsl`.
  if (GetParam().NamespaceName != "bsl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target() {
      auto e1 = bsl::make_unexpected_error<int>(1);
      e1.error();
      e1.value(); // [[unsafe]]
      bsl::make_unexpected_error<int>(1).error();

      auto e2 = bsl::make_unexpected_error<int, bsl::string>("x");
      e2.error();
      e2.value(); // [[unsafe]]

      bsl::expected<int, int> e3;
      e3 = bsl::make_unexpected_error<int>(1);
      e3.error();
      e3.value(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target(bsl::allocator<> a, bsl::string s) {
      auto e1 = bsl::make_unexpected_error<int>(bsl::allocator_arg, a, s);
      e1.error();
      e1.value(); // [[unsafe]]

      auto e2 = bsl::make_unexpected_error<bsl::string, bsl::string>(
          bsl::allocator_arg, a, "x");
      e2.error();
      e2.value(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    namespace other {
    bsl::expected<int, int> make_unexpected_error(int);
    }

    void target() {
      other::make_unexpected_error(1).error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ConstructThenAssignUnexpected) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target() {
      $ns::expected<int, int> e;
      e = $ns::unexpected(1);
      return *e; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, Assign) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      e = 5;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      e = {};
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      e = 5;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      const $ns::unexpected<int> u(1);
      e = u;
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      e = $ns::unexpected(1);
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return (e = 5).value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      e = $ns::unexpected(1);
      e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (!b)
        return 0;
      a = b;
      return *a;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      if (!b)
        return 0;
      a = std::move(b);
      return *a;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<long, int> b) {
      if (!b)
        return 0;
      a = b;
      return *a;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<$ns::expected<int, int>, int> outer) {
      $ns::expected<int, int> inner($ns::unexpect, 1);
      outer = inner;
      outer.value();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, AssignMakeUnexpected) {
  // `make_unexpected` is only provided by `tl`.
  if (GetParam().NamespaceName != "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      e = $ns::make_unexpected(1);
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      e = $ns::make_unexpected(1);
      return *e; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, AssignUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      e = $ns::unexpected(1);
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      e = 5;
      return e.error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e, bool cond) {
      if (cond)
        e = 5;
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return (e = $ns::unexpected(1)).value(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<int, int> b) {
      a = b;
      return *a; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> a, $ns::expected<long, int> b) {
      a = b;
      return *a; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<$ns::expected<int, int>, int> outer) {
      $ns::expected<int, int> inner($ns::unexpect, 1);
      outer = inner;
      outer.error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, AssignUncheckedVoid) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<void, int> e) {
      e = $ns::unexpected(1);
      e.value(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, Transform) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      auto r = e.transform(add_one);
      return *r;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return e.transform(add_one).value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      auto r = std::move(e).transform(add_one);
      return *r;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target(const $ns::expected<int, int> &e) {
      if (!e)
        return 0;
      return *e.transform(add_one);
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      return e.transform(add_one).error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return *e.transform(add_one).transform(add_one);
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      auto r = e.transform(add_one);
      e = $ns::unexpected(1);
      return *r;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<void, int> e) {
      if (!e)
        return 0;
      return *e.transform([] { return 1; });
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      auto r = e.transform(add_one);
      if (!r)
        return 0;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return *std::move(e).transform([](int &&v) { return v; });
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, TransformToVoid) {
  // `tl::expected<void, E>` has no `value()`.
  if (GetParam().NamespaceName == "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (!e)
        return;
      e.transform([](int) {}).value();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, TransformUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      return *e.transform(add_one); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      return *e.transform(add_one); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<void, int> e) {
      return *e.transform([] { return 1; }); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      auto r = e.transform(add_one);
      e = 5;
      return *r; // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, TransformError) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      auto r = e.transform_error(add_one);
      return r.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return *e.transform_error(add_one);
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<void, int> e) {
      if (e)
        return 0;
      return e.transform_error(add_one).error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      auto r = e.transform_error(add_one);
      if (r)
        return 0;
      return e.error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      return std::move(e).transform_error([](int &&v) { return v; }).error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, TransformErrorUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      return e.transform_error(add_one).error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return e.transform_error(add_one).error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, Map) {
  // `map` and `map_error` are only provided by `tl`.
  if (GetParam().NamespaceName != "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return *e.map(add_one);
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      return e.map_error(add_one).error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<void, int> e) {
      if (!e)
        return 0;
      return *e.map([] { return 1; });
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, MapUnchecked) {
  // `map` and `map_error` are only provided by `tl`.
  if (GetParam().NamespaceName != "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      return *e.map(add_one); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    constexpr auto add_one = [](int v) { return v + 1; };

    int target($ns::expected<int, int> e) {
      return e.map_error(add_one).error(); // [[unsafe:error]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, MapToReference) {
  // `map` and `map_error` are only provided by `tl`. They decay the result of
  // the callable.
  if (GetParam().NamespaceName != "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int &identity(int &v);

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return *e.map(identity);
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int &identity(int &v);

    int target($ns::expected<int, int> e) {
      if (e)
        return 0;
      return e.map_error(identity).error();
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, MapErrorToVoid) {
  // Only `tl` allows mapping the error to `void`.
  if (GetParam().NamespaceName != "tl")
    GTEST_SKIP();

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return *e.map_error([](int) {});
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    void target($ns::expected<int, int> e) {
      if (e)
        return;
      e.map_error([](int) {}).error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return *e.map_error([](int) {}); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, Forward) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &e) {
      if (!e)
        return 0;
      return *std::forward<$ns::expected<int, int> &>(e);
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      return std::forward<$ns::expected<int, int>>(e).value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &e) {
      if (e)
        return 0;
      return std::forward<$ns::expected<int, int> &>(e).error();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &e) {
      if (!std::forward<$ns::expected<int, int> &>(e))
        return 0;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &e) {
      std::forward<$ns::expected<int, int> &>(e).emplace(1);
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      if (!e)
        return 0;
      $ns::expected<int, int> r = std::forward<$ns::expected<int, int>>(e);
      return *r;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, ForwardUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      return *std::forward<$ns::expected<int, int>>(e); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &e) {
      if (e)
        return 0;
      return *std::forward<$ns::expected<int, int> &>(e); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &e) {
      if (!e)
        return 0;
      return std::forward<$ns::expected<int, int> &>(e).error(); // [[unsafe:error]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> e) {
      $ns::expected<int, int> r = std::forward<$ns::expected<int, int>>(e);
      return *r; // [[unsafe]]
    }
  )");
}

// The "has_value" property of an expected returned by an indirect call must be
// initialized at the call, so that a check in one branch is kept after the
// join.
TEST_P(UncheckedExpectedAccessTest, CallThroughFunctionPointer) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> (*fp)(), bool cond) {
      auto e = fp();
      if (cond) {
        if (!e)
          return 0;
      }
      if (cond)
        return *e;
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> (*fp)()) {
      auto e = fp();
      if (e)
        return *e;
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct S {};

    int target(S s, $ns::expected<int, int> (S::*mp)(), bool cond) {
      auto e = (s.*mp)();
      if (cond) {
        if (!e)
          return 0;
      }
      if (cond)
        return *e;
      return 0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, CallThroughFunctionPointerUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> (*fp)()) {
      return *fp(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> (*fp)(), bool cond) {
      auto e = fp();
      if (cond) {
        if (!e)
          return 0;
      }
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    struct S {};

    int target(S s, $ns::expected<int, int> (S::*mp)()) {
      return *(s.*mp)(); // [[unsafe]]
    }
  )");
}

// Same as above for calls returning a reference to an expected.
TEST_P(UncheckedExpectedAccessTest, CallReturningReference) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &(*fp)(), bool cond) {
      auto e = fp();
      if (cond) {
        if (!e)
          return 0;
      }
      if (cond)
        return *e;
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    $ns::expected<int, int> &get_ref();

    int target(bool cond) {
      auto e = get_ref();
      if (cond) {
        if (!e)
          return 0;
      }
      if (cond)
        return *e;
      return 0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, CallReturningReferenceUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &(*fp)(), bool cond) {
      auto e = fp();
      if (cond) {
        if (!e)
          return 0;
      }
      return *e; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &(*fp)()) {
      return *fp(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &(*fp)()) {
      if (!fp())
        return 0;
      return *fp(); // [[unsafe]]
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, CallReturningReferenceBinding) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &(*fp)()) {
      auto &e = fp();
      if (!e)
        return 0;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target(const $ns::expected<int, int> &(*fp)()) {
      const auto &e = fp();
      if (!e)
        return 0;
      return *e;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> &(*fp)()) {
      auto &e = fp();
      return *e; // [[unsafe]]
    }
  )");
}

// Same as above for calls returning a pointer to an expected.
TEST_P(UncheckedExpectedAccessTest, CallReturningPointer) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> *(*fp)()) {
      auto *p = fp();
      if (!*p)
        return 0;
      return **p;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> *(*fp)()) {
      auto *p = fp();
      if (!p->has_value())
        return 0;
      return p->value();
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> *(*fp)(), bool cond) {
      auto *p = fp();
      if (cond) {
        if (!*p)
          return 0;
      }
      if (cond)
        return **p;
      return 0;
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    $ns::expected<int, int> *get_ptr();

    int target(bool cond) {
      auto *p = get_ptr();
      if (cond) {
        if (!*p)
          return 0;
      }
      if (cond)
        return **p;
      return 0;
    }
  )");
}

TEST_P(UncheckedExpectedAccessTest, CallReturningPointerUnchecked) {
  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> *(*fp)()) {
      return **fp(); // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> *(*fp)(), bool cond) {
      auto *p = fp();
      if (cond) {
        if (!*p)
          return 0;
      }
      return **p; // [[unsafe]]
    }
  )");

  ExpectDiagnosticsFor(R"(
    #include "unchecked_expected_access_test.h"

    int target($ns::expected<int, int> *(*fp)()) {
      if (!*fp())
        return 0;
      return **fp(); // [[unsafe]]
    }
  )");
}

} // namespace clang::dataflow::test
