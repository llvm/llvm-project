//===- unittest/Format/FormatTestSafeCxx.cpp - Safe C++ formatting tests --===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FormatTestBase.h"

#define DEBUG_TYPE "format-test-safecxx"

namespace clang {
namespace format {
namespace test {
namespace {

class FormatTestSafeCxx : public FormatTestBase {
protected:
  // Code after `#feature on safety`, which makes it Safe C++.
  void verifySafe(StringRef Code, const FormatStyle &Style = getLLVMStyle()) {
    verifyFormat(("#feature on safety\n" + Code).str(), Style);
  }
  void verifySafe(StringRef Expected, StringRef Code,
                  const FormatStyle &Style = getLLVMStyle()) {
    verifyFormat(("#feature on safety\n" + Expected).str(),
                 ("#feature on safety\n" + Code).str(), Style);
  }
};

TEST_F(FormatTestSafeCxx, BorrowDeclarators) {
  verifySafe("int^ f(const int^ p, self^, const self^) safe;");
  verifySafe("int^ f(const int^ p) safe;", "int ^f(const int ^ p) safe;");
  verifySafe("std2::vector<const int^> v;");
  verifySafe("int g(int^^ p) safe;");
  verifySafe("int total(const Ts^... xs) safe;");
  // Whatever the style says for pointers and references.
  FormatStyle Style = getLLVMStyle();
  Style.PointerAlignment = FormatStyle::PAS_Right;
  Style.ReferenceAlignment = FormatStyle::RAS_Right;
  verifySafe("int^ f(int &r, int *p, const int^ b);", Style);
  Style.PointerAlignment = FormatStyle::PAS_Middle;
  Style.ReferenceAlignment = FormatStyle::RAS_Middle;
  verifySafe("int^ f(int & r, int * p, const int^ b);", Style);
}

TEST_F(FormatTestSafeCxx, BorrowExpressions) {
  verifySafe("int^ m = ^mut x;");
  verifySafe("const int^ r = ^const x;");
  verifySafe("const int^ r = ^x;", "const int^ r = ^ x;");
  verifySafe("int^^ b = ^ ^x;");
  verifySafe("f(^const *o, ^mut v[0], ^(c ? a : b));");
  verifySafe("int y = *r ^ 3;");
  verifySafe("int z = a ^ b;");
  verifySafe("mut *m = 2;", "mut * m = 2;");
  verifySafe("mut v.push_back(^const y);");
  verifySafe("int z = sum(rel v) + cpy *p;");
}

TEST_F(FormatTestSafeCxx, Lifetimes) {
  verifySafe("struct holder/(a) {\n"
             "  const int^/a value;\n"
             "  std2::str/a name;\n"
             "  const node/a^/a next;\n"
             "};");
  verifySafe(
      "auto pick/(a, b where b : a)(int^/a x, int^/b y) safe -> int^/a;");
  verifySafe("const char^/static s;");
  verifySafe("int/static n;");
  verifySafe("extern Box<int>/static b;");
  verifySafe("void f(Box<int>/a b, V<int>/a c);");
  // No line break before one, even in a line that is too long.
  verifySafe("template <class R, class... Args>\n"
             "class [[unsafe::send(false), unsafe::sync(false)]] "
             "function<R(Args...) const>/(b = static) {\n"
             "  int x;\n"
             "};");
  // Division written with spaces is division.
  verifySafe("int q = a / b;", "int q = a / b;");
}

TEST_F(FormatTestSafeCxx, ArrayAndSliceTypes) {
  verifySafe("[int; 3] a{1, 2, 3};");
  verifySafe("const [int; dyn]^ s = ^const a;");
  verifySafe("int first(const [int; dyn]^ s) safe;");
  verifySafe("int x = a[i];");
  verifySafe("auto f = [](int x) { return x; };");
  verifySafe("[[nodiscard]] int f();");
}

TEST_F(FormatTestSafeCxx, Choice) {
  verifySafe("choice shape {\n"
             "  empty,\n"
             "  circle(double),\n"
             "  square(double),\n"
             "};");
  verifySafe("choice shape {\n"
             "  empty,\n"
             "  circle(double),\n"
             "};",
             "choice shape{empty,circle( double ),};");
}

TEST_F(FormatTestSafeCxx, Match) {
  verifySafe("double area(shape s) safe {\n"
             "  return match (s) -> double {\n"
             "    .empty => 0.0;\n"
             "    .circle(r) => 3.0 * r * r;\n"
             "  };\n"
             "}");
  verifySafe("int f(std2::optional<int> o) safe {\n"
             "  return match (o) -> int {\n"
             "    .some(x) => x;\n"
             "    .none => 0;\n"
             "  };\n"
             "}",
             "int f(std2::optional<int> o) safe {\n"
             "  return match(o)->int{.some(x)=>x; .none=>0;};\n"
             "}");
  // A member or a qualified function named match is a call.
  verifySafe("bool b = x.match(y) && ctre::match(s);");
}

TEST_F(FormatTestSafeCxx, LeadingPeriod) {
  verifySafe("std2::optional<int> f(bool b) safe {\n"
             "  if (b)\n"
             "    return .none;\n"
             "  return .some(1);\n"
             "}",
             "std2::optional<int> f(bool b) safe {\n"
             "  if (b)\n"
             "    return.none;\n"
             "  return.some(1);\n"
             "}");
  verifySafe("g(.none, x.y, f().z, a[0].b);");
  verifySafe("auto o = cond ? .some(1) : .none;");
}

TEST_F(FormatTestSafeCxx, InterfacesAndImpl) {
  verifySafe("interface named {\n"
             "  int id(const self^) safe;\n"
             "};");
  verifySafe("impl widget : named {\n"
             "  int id(const self^) safe override { return self->n; }\n"
             "};",
             "impl widget:named{int id(const self^)safe override{return "
             "self->n;}};");
  verifySafe("template <class T> int f(const T^ t) safe {\n"
             "  if constexpr (impl<T, named>)\n"
             "    return t.named::id();\n"
             "  return impl<T, named>::count();\n"
             "}");
}

TEST_F(FormatTestSafeCxx, UnsafeBlocks) {
  verifySafe("void f() safe {\n"
             "  unsafe {\n"
             "    int *p = &w;\n"
             "    *p = 4;\n"
             "  }\n"
             "}");
}

TEST_F(FormatTestSafeCxx, LiteralsAndTraits) {
  verifySafe("auto a = \"abc\"s2;");
  verifySafe("auto b = u8\"abc\"sv2;");
  verifySafe("static_assert(int~is_trivially_copyable);");
}

TEST_F(FormatTestSafeCxx, OnlyInsideTheFeature) {
  verifyFormat("int f(int a, int b) { return a ^ b / c; }");
  verifyFormat("#feature on safety\n"
               "int^ f(int^ p) safe;\n"
               "#feature off safety\n"
               "int g(int a, int b) { return a ^ b; }");
  // `^` in Objective-C is a block, untouched.
  verifyFormat("void (^block)(int) = ^(int x) {\n"
               "  f(x);\n"
               "};",
               getGoogleStyle(FormatStyle::LK_ObjC));
}

} // namespace
} // namespace test
} // namespace format
} // namespace clang
