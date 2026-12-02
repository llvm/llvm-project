//===-- CPlusPlusLanguageTest.cpp -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "Plugins/Language/CPlusPlus/CPlusPlusLanguage.h"
#include "Plugins/Language/CPlusPlus/CPlusPlusNameParser.h"
#include "TestingSupport/SubsystemRAII.h"
#include "lldb/Interpreter/OptionGroupLanguageExpression.h"
#include "lldb/Target/Target.h"
#include "lldb/Version/Version.h"
#include "lldb/lldb-enumerations.h"
#include "llvm/Support/Error.h"
#include "llvm/Testing/Support/Error.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <optional>

using namespace lldb_private;

TEST(CPlusPlusLanguage, MethodNameParsing) {
  struct TestCase {
    std::string input;
    std::string return_type, context, basename, arguments, qualifiers,
        scope_qualified_name;
  };

  TestCase test_cases[] = {
      {"main(int, char *[]) ", "", "", "main", "(int, char *[])", "", "main"},
      {"foo::bar(baz) const", "", "foo", "bar", "(baz)", "const", "foo::bar"},
      {"foo::~bar(baz)", "", "foo", "~bar", "(baz)", "", "foo::~bar"},
      {"a::b::c::d(e,f)", "", "a::b::c", "d", "(e,f)", "", "a::b::c::d"},
      {"void f(int)", "void", "", "f", "(int)", "", "f"},
      {"std::vector<int>foo::bar()", "std::vector<int>", "foo", "bar", "()", "",
       "foo::bar"},
      {"int foo::bar::func01(int a, double b)", "int", "foo::bar", "func01",
       "(int a, double b)", "", "foo::bar::func01"},
      {"foo(struct AStruct)", "", "", "foo", "(struct AStruct)", "", "foo"},
      {"struct foo(class a)", "", "", "struct foo", "(class a)", "",
       "struct foo"},
      {"struct AStruct struct_foo(class class_::_AClass)", "struct AStruct", "",
       "struct_foo", "(class class_::_AClass)", "", "struct_foo"},
      {"class_(enum_arg)", "", "", "class_", "(enum_arg)", "", "class_"},
      {"struct AStruct a::b::c(class AClass)", "struct AStruct", "a::b", "c",
       "(class AClass)", "", "a::b::c"},
      {"struct ns::AStruct const & A::f(void) const",
       "struct ns::AStruct const &", "A", "f", "(void)", "const", "A::f"},
      {"union AUnion A<enum AEnum>::fn(void)", "union AUnion", "A<enum AEnum>",
       "fn", "(void)", "", "A<enum AEnum>::fn"},

      // Operators
      {"std::basic_ostream<char, std::char_traits<char> >& "
       "std::operator<<<std::char_traits<char> >(std::basic_ostream<char, "
       "std::char_traits<char> >&, char const*)",
       "std::basic_ostream<char, std::char_traits<char> >&", "std",
       "operator<<<std::char_traits<char> >",
       "(std::basic_ostream<char, std::char_traits<char> >&, char const*)", "",
       "std::operator<<<std::char_traits<char> >"},
      {"operator delete[](void*, clang::ASTContext const&, unsigned long)", "",
       "", "operator delete[]",
       "(void*, clang::ASTContext const&, unsigned long)", "",
       "operator delete[]"},
      {"std::optional<clang::PostInitializer>::operator bool() const", "",
       "std::optional<clang::PostInitializer>", "operator bool", "()", "const",
       "std::optional<clang::PostInitializer>::operator bool"},
      {"(anonymous namespace)::FactManager::operator[](unsigned short)", "",
       "(anonymous namespace)::FactManager", "operator[]", "(unsigned short)",
       "", "(anonymous namespace)::FactManager::operator[]"},
      {"const int& std::map<int, pair<short, int>>::operator[](short) const",
       "const int&", "std::map<int, pair<short, int>>", "operator[]", "(short)",
       "const", "std::map<int, pair<short, int>>::operator[]"},
      {"CompareInsn::operator()(llvm::StringRef, InsnMatchEntry const&)", "",
       "CompareInsn", "operator()", "(llvm::StringRef, InsnMatchEntry const&)",
       "", "CompareInsn::operator()"},
      {"std::optional<llvm::MCFixupKind>::operator*() const &", "",
       "std::optional<llvm::MCFixupKind>", "operator*", "()", "const &",
       "std::optional<llvm::MCFixupKind>::operator*"},
      {"auto std::__1::ranges::__begin::__fn::operator()[abi:v160000]<char "
       "const, 18ul>(char const (&) [18ul]) const",
       "auto", "std::__1::ranges::__begin::__fn",
       "operator()[abi:v160000]<char const, 18ul>", "(char const (&) [18ul])",
       "const",
       "std::__1::ranges::__begin::__fn::operator()[abi:v160000]<char const, "
       "18ul>"},
      {"bool Ball[abi:BALL]<int>::operator<<[abi:operator]<int>(int)", "bool",
       "Ball[abi:BALL]<int>", "operator<<[abi:operator]<int>", "(int)", "",
       "Ball[abi:BALL]<int>::operator<<[abi:operator]<int>"},
      {"bool Ball[abi:BALL]<int>::operator>>[abi:operator]<int>(int)", "bool",
       "Ball[abi:BALL]<int>", "operator>>[abi:operator]<int>", "(int)", "",
       "Ball[abi:BALL]<int>::operator>>[abi:operator]<int>"},
      // Internal classes
      {"operator<<(Cls, Cls)::Subclass::function()", "",
       "operator<<(Cls, Cls)::Subclass", "function", "()", "",
       "operator<<(Cls, Cls)::Subclass::function"},
      {"SAEC::checkFunction(context&) const::CallBack::CallBack(int)", "",
       "SAEC::checkFunction(context&) const::CallBack", "CallBack", "(int)", "",
       "SAEC::checkFunction(context&) const::CallBack::CallBack"},
      // Anonymous namespace
      {"XX::(anonymous namespace)::anon_class::anon_func() const", "",
       "XX::(anonymous namespace)::anon_class", "anon_func", "()", "const",
       "XX::(anonymous namespace)::anon_class::anon_func"},

      // Lambda
      {"main::{lambda()#1}::operator()() const::{lambda()#1}::operator()() "
       "const",
       "", "main::{lambda()#1}::operator()() const::{lambda()#1}", "operator()",
       "()", "const",
       "main::{lambda()#1}::operator()() const::{lambda()#1}::operator()"},

      // Function pointers
      {"string (*f(vector<int>&&))(float)", "", "", "f", "(vector<int>&&)", "",
       "f"},
      {"void (*&std::_Any_data::_M_access<void (*)()>())()", "",
       "std::_Any_data", "_M_access<void (*)()>", "()", "",
       "std::_Any_data::_M_access<void (*)()>"},
      {"void (*(*(*(*(*(*(*(* const&func1(int))())())())())())())())()", "", "",
       "func1", "(int)", "", "func1"},

      // Decltype
      {"decltype(nullptr)&& std::forward<decltype(nullptr)>"
       "(std::remove_reference<decltype(nullptr)>::type&)",
       "decltype(nullptr)&&", "std", "forward<decltype(nullptr)>",
       "(std::remove_reference<decltype(nullptr)>::type&)", "",
       "std::forward<decltype(nullptr)>"},

      // Templates
      {"vector<int > foo::bar::func(int)", "vector<int >", "foo::bar", "func",
       "(int)", "", "foo::bar::func"},
      {"void llvm::PM<llvm::Module, llvm::AM<llvm::Module>>::"
       "addPass<llvm::VP>(llvm::VP)",
       "void", "llvm::PM<llvm::Module, llvm::AM<llvm::Module>>",
       "addPass<llvm::VP>", "(llvm::VP)", "",
       "llvm::PM<llvm::Module, llvm::AM<llvm::Module>>::"
       "addPass<llvm::VP>"},
      {"void std::vector<Class, std::allocator<Class> >"
       "::_M_emplace_back_aux<Class const&>(Class const&)",
       "void", "std::vector<Class, std::allocator<Class> >",
       "_M_emplace_back_aux<Class const&>", "(Class const&)", "",
       "std::vector<Class, std::allocator<Class> >::"
       "_M_emplace_back_aux<Class const&>"},
      {"unsigned long llvm::countTrailingOnes<unsigned int>"
       "(unsigned int, llvm::ZeroBehavior)",
       "unsigned long", "llvm", "countTrailingOnes<unsigned int>",
       "(unsigned int, llvm::ZeroBehavior)", "",
       "llvm::countTrailingOnes<unsigned int>"},
      {"std::enable_if<(10u)<(64), bool>::type llvm::isUInt<10u>(unsigned "
       "long)",
       "std::enable_if<(10u)<(64), bool>::type", "llvm", "isUInt<10u>",
       "(unsigned long)", "", "llvm::isUInt<10u>"},
      {"f<A<operator<(X,Y)::Subclass>, sizeof(B)<sizeof(C)>()", "", "",
       "f<A<operator<(X,Y)::Subclass>, sizeof(B)<sizeof(C)>", "()", "",
       "f<A<operator<(X,Y)::Subclass>, sizeof(B)<sizeof(C)>"},
      {"std::optional<llvm::MCFixupKind>::operator*() const volatile &&", "",
       "std::optional<llvm::MCFixupKind>", "operator*", "()",
       "const volatile &&", "std::optional<llvm::MCFixupKind>::operator*"},
      {"void foo<Dummy<char [10]>>()", "void", "", "foo<Dummy<char [10]>>",
       "()", "", "foo<Dummy<char [10]>>"},
      {"void foo<Bar<Bar<int>[10]>>()", "void", "", "foo<Bar<Bar<int>[10]>>",
       "()", "", "foo<Bar<Bar<int>[10]>>"},
      {"void foo<Bar[10]>()", "void", "", "foo<Bar[10]>", "()", "",
       "foo<Bar[10]>"},
      {"void foo<Bar[]>()", "void", "", "foo<Bar[]>", "()", "", "foo<Bar[]>"},
      {"class std::_Func_base<bool, int> * std::_Func_class<bool, "
       "int>::_Getimpl(void) const",
       "class std::_Func_base<bool, int> *", "std::_Func_class<bool, int>",
       "_Getimpl", "(void)", "const", "std::_Func_class<bool, int>::_Getimpl"},
      {"struct AStruct foo<struct AStruct>(void)", "struct AStruct", "",
       "foo<struct AStruct>", "(void)", "", "foo<struct AStruct>"},

      // auto return type
      {"auto std::test_return_auto<int>() const", "auto", "std",
       "test_return_auto<int>", "()", "const", "std::test_return_auto<int>"},
      {"decltype(auto) std::test_return_auto<int>(int) const", "decltype(auto)",
       "std", "test_return_auto<int>", "(int)", "const",
       "std::test_return_auto<int>"},

      // abi_tag on class method
      {"v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<int>> "
       "v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<int>>"
       "::method2<v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<"
       "int>>>(int, v1::v2::Dummy<int>) const &&",
       // Return type
       "v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<int>>",
       // Context
       "v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<int>>",
       // Basename
       "method2<v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<"
       "int>>>",
       // Args, qualifiers
       "(int, v1::v2::Dummy<int>)", "const &&",
       // Full scope-qualified name without args
       "v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<int>>"
       "::method2<v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<"
       "int>>>"},

      // abi_tag on free function and template argument
      {"v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<int>> "
       "v1::v2::with_tag_in_ns[abi:f1][abi:f2]<v1::v2::Dummy[abi:c1][abi:c2]"
       "<v1::v2::Dummy[abi:c1][abi:c2]<int>>>(int, v1::v2::Dummy<int>) const "
       "&&",
       // Return type
       "v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::Dummy[abi:c1][abi:c2]<int>>",
       // Context
       "v1::v2",
       // Basename
       "with_tag_in_ns[abi:f1][abi:f2]<v1::v2::Dummy[abi:c1][abi:c2]<v1::v2::"
       "Dummy[abi:c1][abi:c2]<int>>>",
       // Args, qualifiers
       "(int, v1::v2::Dummy<int>)", "const &&",
       // Full scope-qualified name without args
       "v1::v2::with_tag_in_ns[abi:f1][abi:f2]<v1::v2::Dummy[abi:c1][abi:c2]<"
       "v1::v2::Dummy[abi:c1][abi:c2]<int>>>"},

      // abi_tag with special characters
      {"auto ns::with_tag_in_ns[abi:special tag,0.0][abi:special "
       "tag,1.0]<Dummy<int>>"
       "(float) const &&",
       // Return type
       "auto",
       // Context
       "ns",
       // Basename
       "with_tag_in_ns[abi:special tag,0.0][abi:special tag,1.0]<Dummy<int>>",
       // Args, qualifiers
       "(float)", "const &&",
       // Full scope-qualified name without args
       "ns::with_tag_in_ns[abi:special tag,0.0][abi:special "
       "tag,1.0]<Dummy<int>>"},

      // abi_tag on operator overloads
      {"std::__1::error_code::operator bool[abi:v160000]() const", "",
       "std::__1::error_code", "operator bool[abi:v160000]", "()", "const",
       "std::__1::error_code::operator bool[abi:v160000]"},

      {"auto ns::foo::operator[][abi:v160000](size_t) const", "auto", "ns::foo",
       "operator[][abi:v160000]", "(size_t)", "const",
       "ns::foo::operator[][abi:v160000]"},

      {"auto Foo[abi:abc]<int>::operator<<<Foo[abi:abc]<int>>(int) &", "auto",
       "Foo[abi:abc]<int>", "operator<<<Foo[abi:abc]<int>>", "(int)", "&",
       "Foo[abi:abc]<int>::operator<<<Foo[abi:abc]<int>>"},

      {"auto A::operator<=>[abi:tag]<A::B>()", "auto", "A",
       "operator<=>[abi:tag]<A::B>", "()", "",
       "A::operator<=>[abi:tag]<A::B>"}};

  for (const auto &test : test_cases) {
    CPlusPlusLanguage::CxxMethodName method(test.input);
    EXPECT_TRUE(method.IsValid()) << test.input;
    if (method.IsValid()) {
      EXPECT_EQ(test.return_type, method.GetReturnType().str());
      EXPECT_EQ(test.context, method.GetContext().str());
      EXPECT_EQ(test.basename, method.GetBasename().str());
      EXPECT_EQ(test.arguments, method.GetArguments().str());
      EXPECT_EQ(test.qualifiers, method.GetQualifiers().str());
      EXPECT_EQ(test.scope_qualified_name, method.GetScopeQualifiedName());
    }
  }
}

TEST(CPlusPlusLanguage, InvalidMethodNameParsing) {
  // Tests that we correctly reject malformed function names

  std::string test_cases[] = {
      "int Foo::operator[]<[10>()",
      "Foo::operator bool[10]()",
      "auto A::operator<<<(int)",
      "auto A::operator>>>(int)",
      "auto A::operator<<<Type[abi:tag]<>(int)",
      "auto A::operator<<<Type[abi:tag]<Type<int>>(int)",
      "auto A::foo[(int)",
      "auto A::foo[](int)",
      "auto A::foo[bar](int)",
      "auto A::foo[abi](int)",
      "auto A::foo[abi:(int)",
  };

  for (const auto &name : test_cases) {
    CPlusPlusLanguage::CxxMethodName method{name};
    EXPECT_FALSE(method.IsValid()) << name;
  }
}

TEST(CPlusPlusLanguage, AbiContainsPath) {
  using Match = std::initializer_list<llvm::StringRef>;
  using NoMatch = std::initializer_list<llvm::StringRef>;

  struct TestCase {
    std::string input;
    Match matches;
    NoMatch no_matches;
  };

  // NOTE: Constraints to avoid testing/matching unreachable states:
  // (see specification for more information
  // https://clang.llvm.org/docs/ItaniumMangleAbiTags.html)
  // - ABI tags must appear in a specific order: func[abi:TAG1][abi:TAG2] is
  //   valid, but func[abi:TAG2][abi:TAG1] is not.
  // - Invalid functions are filtered during module lookup and not set here.

  const std::initializer_list<TestCase> test_cases = {
      // function with abi_tag
      TestCase{"func[abi:TAG1][abi:TAG2]()",
               Match{"func", "func[abi:TAG1]", "func[abi:TAG2]"},
               NoMatch{"func[abi:WRONG_TAG]"}},
      TestCase{"Foo::Bar::baz::func(Ball[abi:CTX_TAG]::Val )",
               Match{"func", "baz::func", "Bar::baz::func"},
               NoMatch{"baz", "baz::fun"}},
      TestCase{"second::first::func[abi:FUNC_TAG]()",
               Match{"func", "func[abi:FUNC_TAG]", "first::func",
                     "first::func[abi:FUNC_TAG]"},
               NoMatch{"func[abi:WRONG_TAG]", "funcc[abi:FUNC_TAG]",
                       "fun[abi:FUNC_TAG]", "func[abi:FUNC_TA]",
                       "func[abi:UNC_TAG]", "func[abi::FUNC_TAG]",
                       "second::func"}},
      // function with abi_tag and template
      TestCase{"ns::Animal func[abi:FUNC_TAG]<ns::Animal>()",
               Match{
                   "func<ns::Animal>",
                   "func[abi:FUNC_TAG]",
                   "func[abi:FUNC_TAG]<ns::Animal>",
                   "func",
               },
               NoMatch{"nn::func<ns::Plane>"}},
      TestCase{"Ball[abi:STRUCT_TAG]<int> "
               "first::func[abi:FUNC_TAG]<Ball[abi:STRUCT_TAG]<int>>()",
               Match{"func", "func[abi:FUNC_TAG]", "first::func"},
               NoMatch{"func[abi:STRUCT_TAG]"}},
      // first context with abi_tag
      TestCase{"second::first[abi:CTX_TAG]::func()",
               Match{"func", "first::func", "first[abi:CTX_TAG]::func"},
               NoMatch{"first[abi:CTX_TAG]", "first[abi:WRONG_CTX_TAG]::func",
                       "first::func[abi:WRONG_FUNC_TAG]",
                       "first:func[abi:CTX_TAG]", "second::func"}},
      // templated context
      TestCase{"second::first[abi:CTX_TAG]<SomeClass>::func[abi:FUNC_TAG]()",
               Match{"first::func", "first[abi:CTX_TAG]::func",
                     "first::func[abi:FUNC_TAG]", "first<SomeClass>::func",
                     "first[abi:CTX_TAG]<SomeClass>::func",
                     "first[abi:CTX_TAG]<SomeClass>::func[abi:FUNC_TAG]",
                     "second::first::func"},
               NoMatch{"first::func[abi:CTX_TAG]", "first[abi:FUNC_TAG]::func",
                       "first::func<SomeClass>",
                       "second[abi:CTX_TAG]::first::func"}},
      // `::` inside of template arguments doesn't start a scope
      TestCase{"ns::Class<A::B>::func()",
               Match{"func", "Class::func", "ns::Class::func",
                     "Class<A::B>::func"},
               NoMatch{"B::func", "A::B::func", "s::Class::func"}},
      // The angle brackets of operator names are not template brackets.
      TestCase{"Foo::operator<(int)::Local::func()",
               Match{"func", "Local::func", "operator<(int)::Local::func",
                     "Foo::operator<(int)::Local::func"},
               NoMatch{"Other::func", "operator>(int)::Local::func"}},
      TestCase{"Foo::operator>(int)::Local::func()",
               Match{"func", "Local::func", "operator>(int)::Local::func",
                     "Foo::operator>(int)::Local::func"},
               NoMatch{"Other::func", "operator<(int)::Local::func"}},
      TestCase{"Foo::operator<<(int)::Local::func()",
               Match{"Local::func", "operator<<(int)::Local::func"},
               NoMatch{"operator<(int)::Local::func"}},
      TestCase{"Foo::operator>>(int)::Local::func()",
               Match{"Local::func", "operator>>(int)::Local::func"},
               NoMatch{"operator>(int)::Local::func"}},
      TestCase{"Foo::operator->()::Local::func()",
               Match{"Local::func", "operator->()::Local::func"},
               NoMatch{"operator>()::Local::func"}},
      TestCase{"Foo::operator<=>(Foo const&)::Local::func()",
               Match{"Local::func", "operator<=>(Foo const&)::Local::func"},
               NoMatch{"operator<(Foo const&)::Local::func"}},
      // Names as the demangler prints them: an operator and its template
      // arguments are not separated, `operator<<ns::X>` is `operator<` with the
      // argument `ns::X`.
      TestCase{"bool A::operator<<double>(double) const",
               Match{"operator<", "A::operator<", "operator<<double>"},
               NoMatch{"operator<<", "operator<=", "operator<=>", "operator>"}},
      TestCase{"bool A::operator<<ns::X>(ns::X) const",
               Match{"operator<", "operator<<ns::X>"},
               NoMatch{"operator<<", "operator<<ns::Y>"}},
      TestCase{"void A::operator<<<ns::X>(ns::X) const",
               Match{"operator<<", "operator<<<ns::X>"},
               NoMatch{"operator<", "operator<=", "operator<<<ns::Y>"}},
      TestCase{"bool A::operator<=<ns::X>(ns::X) const",
               Match{"operator<="},
               NoMatch{"operator<", "operator<<", "operator<=>"}},
      TestCase{"int A::operator<=><ns::X>(ns::X) const",
               Match{"operator<=>"}, NoMatch{"operator<", "operator<="}},
      TestCase{"bool A::operator><ns::X>(ns::X) const",
               Match{"operator>"},
               NoMatch{"operator>>", "operator>=", "operator->", "operator<"}},
      TestCase{"void A::operator>><ns::X>(ns::X) const",
               Match{"operator>>", "A::operator>>"}, NoMatch{"operator>"}},
      TestCase{"int A::operator->*<ns::X>(ns::X) const",
               Match{"operator->*"}, NoMatch{"operator->", "operator>"}},
      TestCase{"void A::operator()<ns::X>(ns::X) const",
               Match{"operator()"}, NoMatch{"operator<", "operator>"}},
      // A local class in such an operator. The `::` of the template argument
      // is not a scope separator.
      TestCase{"bool A::operator<<ns::X>(ns::X) const::Local::func()",
               Match{"func", "Local::func"},
               NoMatch{"Other::func", "X::Local::func"}},
      TestCase{"void A::operator<<<ns::X>(ns::X) const::Local::func()",
               Match{"func", "Local::func"}, NoMatch{"X::Local::func"}},
      TestCase{"bool A::operator><ns::X>(ns::X) const::Local::func()",
               Match{"func", "Local::func"}, NoMatch{"X::Local::func"}},
      TestCase{"void A::operator>><ns::X>(ns::X) const::Local::func()",
               Match{"func", "Local::func"}, NoMatch{"X::Local::func"}},
      // multiple abi tag
      TestCase{"func[abi:TAG1][abi:TAG2]()",
               Match{"func", "func[abi:TAG1]", "func[abi:TAG2]"},
               NoMatch{"func[abi:WRONG_TAG]"}},
      // multiple two context twice with abi_tag
      TestCase{"first[abi:CTX_TAG1][abi:CTX_TAG2]::func[abi:FUNC_TAG]::first::"
               "func(int)",
               Match{"first::func", "func", "first::func::first::func"},
               NoMatch{"first[abi:CTX_TAG1]", "func[abi:FUNC_TAG]",
                       "func::first", "first::func::first"}},
      // operator overload
      TestCase{"Ball[abi:CTX_TAG]<int>::operator<[abi:OPERATOR]<int>(int)",
               Match{"operator<", "operator<[abi:OPERATOR]", "Ball::operator<"},
               NoMatch{"operator<<", "Ball::operator<<"}},
      TestCase{
          "Ball[abi:CTX_TAG]<int>::operator[][abi:OPERATOR]<int>(int)",
          Match{"Ball[abi:CTX_TAG]::operator[][abi:OPERATOR]", "operator[]",
                "Ball::operator[]", "Ball::operator[][abi:OPERATOR]",
                "Ball[abi:CTX_TAG]::operator[]"},
          NoMatch{"operator_", "operator>>", "Ball[abi:OPERATOR]::operator[]"}},
      TestCase{"Ball[abi:CTX_TAG]<int>::operator<<[abi:OPERATOR]<int>(int)",
               Match{"Ball::operator<<<int>", "operator<<",
                     "operator<<[abi:OPERATOR]", "operator<<<int>",
                     "Ball[abi:CTX_TAG]<int>::operator<<[abi:OPERATOR]<int>"},
               NoMatch{"operator<", "operator<<<long>",
                       "Ball<long>::operator<<<int>",
                       "operator<<[abi:operator]"}},
  };

  for (const auto &[input, matches, no_matches] : test_cases) {
    CPlusPlusLanguage::CxxMethodName method{input};
    EXPECT_TRUE(method.IsValid()) << input;
    if (!method.IsValid())
      continue;

    for (const auto &path : matches) {
      EXPECT_TRUE(method.ContainsPath(path))
          << llvm::formatv("`{0}` should match `{1}`", path, input);
    }

    for (const auto &path : no_matches)
      EXPECT_FALSE(method.ContainsPath(path))
          << llvm::formatv("`{0}` should not match `{1}`", path, input);
  }
}

TEST(CPlusPlusLanguage, ContainsPath) {
  CPlusPlusLanguage::CxxMethodName reference_1(
      "int foo::bar::func01(int a, double b)");
  CPlusPlusLanguage::CxxMethodName reference_2(
      "int foofoo::bar::func01(std::string a, int b)");
  CPlusPlusLanguage::CxxMethodName reference_3("int func01()");
  CPlusPlusLanguage::CxxMethodName reference_4("bar::baz::operator bool()");
  CPlusPlusLanguage::CxxMethodName reference_5(
      "bar::baz::operator bool<int, Type<double>>()");
  CPlusPlusLanguage::CxxMethodName reference_6(
      "bar::baz::operator<<<Type<double>, Type<std::vector<double>>>()");

  EXPECT_TRUE(reference_1.ContainsPath(""));
  EXPECT_TRUE(reference_1.ContainsPath("func01"));
  EXPECT_TRUE(reference_1.ContainsPath("bar::func01"));
  EXPECT_TRUE(reference_1.ContainsPath("foo::bar::func01"));
  EXPECT_FALSE(reference_1.ContainsPath("func"));
  EXPECT_FALSE(reference_1.ContainsPath("baz::func01"));
  EXPECT_FALSE(reference_1.ContainsPath("::bar::func01"));
  EXPECT_FALSE(reference_1.ContainsPath("::foo::baz::func01"));
  EXPECT_FALSE(reference_1.ContainsPath("foo::bar::baz::func01"));
  
  EXPECT_TRUE(reference_2.ContainsPath(""));
  EXPECT_TRUE(reference_2.ContainsPath("foofoo::bar::func01"));
  EXPECT_FALSE(reference_2.ContainsPath("foo::bar::func01"));
  
  EXPECT_TRUE(reference_3.ContainsPath(""));
  EXPECT_TRUE(reference_3.ContainsPath("func01"));
  EXPECT_FALSE(reference_3.ContainsPath("func"));
  EXPECT_FALSE(reference_3.ContainsPath("bar::func01"));

  EXPECT_TRUE(reference_4.ContainsPath(""));
  EXPECT_TRUE(reference_4.ContainsPath("operator"));
  EXPECT_TRUE(reference_4.ContainsPath("operator bool"));
  EXPECT_TRUE(reference_4.ContainsPath("baz::operator bool"));
  EXPECT_TRUE(reference_4.ContainsPath("bar::baz::operator bool"));
  EXPECT_FALSE(reference_4.ContainsPath("az::operator bool"));

  EXPECT_TRUE(reference_5.ContainsPath(""));
  EXPECT_TRUE(reference_5.ContainsPath("operator"));
  EXPECT_TRUE(reference_5.ContainsPath("operator bool"));
  EXPECT_TRUE(reference_5.ContainsPath("operator bool<int, Type<double>>"));
  EXPECT_FALSE(reference_5.ContainsPath("operator bool<int, double>"));
  EXPECT_FALSE(reference_5.ContainsPath("operator bool<int, Type<int>>"));

  EXPECT_TRUE(reference_6.ContainsPath(""));
  EXPECT_TRUE(reference_6.ContainsPath("operator"));
  EXPECT_TRUE(reference_6.ContainsPath("operator<<"));
  EXPECT_TRUE(reference_6.ContainsPath(
      "bar::baz::operator<<<Type<double>, Type<std::vector<double>>>()"));
  EXPECT_FALSE(reference_6.ContainsPath("operator<<<Type<double>>"));
}

TEST(CPlusPlusLanguage, ExtractContextAndIdentifier) {
  struct TestCase {
    std::string input;
    std::string context, basename;
  };

  TestCase test_cases[] = {
      {"main", "", "main"},
      {"main     ", "", "main"},
      {"foo01::bar", "foo01", "bar"},
      {"foo::~bar", "foo", "~bar"},
      {"std::vector<int>::push_back", "std::vector<int>", "push_back"},
      {"operator<<(Cls, Cls)::Subclass::function",
       "operator<<(Cls, Cls)::Subclass", "function"},
      {"std::vector<Class, std::allocator<Class>>"
       "::_M_emplace_back_aux<Class const&>",
       "std::vector<Class, std::allocator<Class>>",
       "_M_emplace_back_aux<Class const&>"},
      {"`anonymous namespace'::foo", "`anonymous namespace'", "foo"},
      {"`operator<<A>'::`2'::B<0>::operator>", "`operator<<A>'::`2'::B<0>",
       "operator>"},
      {"`anonymous namespace'::S::<<::__l2::Foo",
       "`anonymous namespace'::S::<<::__l2", "Foo"},
      // These cases are idiosyncratic in how clang generates debug info for
      // names when we have template parameters. They are not valid C++ names
      // but if we fix this we need to support them for older compilers.
      {"A::operator><A::B>", "A", "operator><A::B>"},
      {"operator><A::B>", "", "operator><A::B>"},
      {"A::operator<<A::B>", "A", "operator<<A::B>"},
      {"operator<<A::B>", "", "operator<<A::B>"},
      {"A::operator<<<A::B>", "A", "operator<<<A::B>"},
      {"operator<<<A::B>", "", "operator<<<A::B>"},
  };

  llvm::StringRef context, basename;
  for (const auto &test : test_cases) {
    EXPECT_TRUE(CPlusPlusLanguage::ExtractContextAndIdentifier(
        test.input, context, basename));
    EXPECT_EQ(test.context, context.str());
    EXPECT_EQ(test.basename, basename.str());
  }

  EXPECT_FALSE(CPlusPlusLanguage::ExtractContextAndIdentifier("void", context,
                                                              basename));
  EXPECT_FALSE(
      CPlusPlusLanguage::ExtractContextAndIdentifier("321", context, basename));
  EXPECT_FALSE(
      CPlusPlusLanguage::ExtractContextAndIdentifier("", context, basename));
  EXPECT_FALSE(CPlusPlusLanguage::ExtractContextAndIdentifier(
      "selector:", context, basename));
  EXPECT_FALSE(CPlusPlusLanguage::ExtractContextAndIdentifier(
      "selector:otherField:", context, basename));
  EXPECT_FALSE(CPlusPlusLanguage::ExtractContextAndIdentifier(
      "abc::", context, basename));
  EXPECT_FALSE(CPlusPlusLanguage::ExtractContextAndIdentifier(
      "f<A<B><C>>", context, basename));

  EXPECT_TRUE(CPlusPlusLanguage::ExtractContextAndIdentifier(
      "A::operator<=><A::B>", context, basename));
  EXPECT_TRUE(CPlusPlusLanguage::ExtractContextAndIdentifier(
      "operator<=><A::B>", context, basename));
}

static std::vector<std::string> GenerateAlternate(llvm::StringRef Name) {
  std::vector<std::string> Strings;
  if (Language *CPlusPlusLang =
          Language::FindPlugin(lldb::eLanguageTypeC_plus_plus)) {
    std::vector<ConstString> Results =
        CPlusPlusLang->GenerateAlternateFunctionManglings(ConstString(Name));
    for (ConstString Str : Results)
      Strings.push_back(std::string(Str.GetStringRef()));
  }
  return Strings;
}

TEST(CPlusPlusLanguage, GenerateAlternateFunctionManglings) {
  using namespace testing;

  SubsystemRAII<CPlusPlusLanguage> lang;

  EXPECT_THAT(GenerateAlternate("_ZN1A1fEv"),
              UnorderedElementsAre("_ZNK1A1fEv", "_ZLN1A1fEv"));
  EXPECT_THAT(GenerateAlternate("_ZN1A1fEa"), Contains("_ZN1A1fEc"));
  EXPECT_THAT(GenerateAlternate("_ZN1A1fEx"), Contains("_ZN1A1fEl"));
  EXPECT_THAT(GenerateAlternate("_ZN1A1fEy"), Contains("_ZN1A1fEm"));
  EXPECT_THAT(GenerateAlternate("_ZN1A1fEai"), Contains("_ZN1A1fEci"));
  EXPECT_THAT(GenerateAlternate("_ZN1AC1Ev"), Contains("_ZN1AC2Ev"));
  EXPECT_THAT(GenerateAlternate("_ZN1AD1Ev"), Contains("_ZN1AD2Ev"));
  EXPECT_THAT(GenerateAlternate("_bogus"), IsEmpty());
}

TEST(CPlusPlusLanguage, CPlusPlusNameParser) {
  // Don't crash.
  CPlusPlusNameParser((const char *)nullptr);
}

TEST(CPlusPlusLanguage, DoesNotMatchCxx) {
  // Test that a symbol name that is NOT C++ does not match C++.

  SubsystemRAII<CPlusPlusLanguage> lang;
  Language *CPlusPlusLang =
      Language::FindPlugin(lldb::eLanguageTypeC_plus_plus);

  EXPECT_TRUE(CPlusPlusLang != nullptr);

  Mangled swiftSymbol("$sS");
  EXPECT_FALSE(CPlusPlusLang->SymbolNameFitsToLanguage(swiftSymbol));
}

TEST(CPlusPlusLanguage, MatchesCxx) {
  // Test that a symbol name that is C++ does match C++ (both Itanium and MSVC).

  SubsystemRAII<CPlusPlusLanguage> lang;
  Language *CPlusPlusLang =
      Language::FindPlugin(lldb::eLanguageTypeC_plus_plus);

  EXPECT_TRUE(CPlusPlusLang != nullptr);

  Mangled itaniumSymbol("_Z3Foo");
  EXPECT_TRUE(CPlusPlusLang->SymbolNameFitsToLanguage(itaniumSymbol));
  Mangled itaniumExtensionSymbol("___Z3Bar_block_invoke");
  EXPECT_TRUE(CPlusPlusLang->SymbolNameFitsToLanguage(itaniumExtensionSymbol));
  Mangled msvcSymbol("??x@@3AH");
  EXPECT_TRUE(CPlusPlusLang->SymbolNameFitsToLanguage(msvcSymbol));
}

TEST(CPlusPlusLanguage, GetVersionWithLanguageInfo) {
  SubsystemRAII<CPlusPlusLanguage> lang;
  std::string info = CPlusPlusLanguage().GetVersionInfo();
  if (info.empty())
    GTEST_SKIP() << "built without VCS revisions";

  // There is one CPlusPlusLanguage instance per C++ dialect, but its
  // information must appear only once.
  std::string version = Language::GetVersionWithLanguageInfo();
  EXPECT_TRUE(llvm::StringRef(version).starts_with(GetVersion()));
  EXPECT_EQ(llvm::StringRef(version).count(info), 1u);
}

struct ManglingSubstitutorTestCase {
  llvm::StringRef mangled;
  llvm::StringRef from;
  llvm::StringRef to;
  llvm::StringRef expected;
  bool expect_error;
};

struct ManglingSubstitutorTestFixture
    : public ::testing::TestWithParam<ManglingSubstitutorTestCase> {};

ManglingSubstitutorTestCase g_mangled_substitutor_type_test_cases[] = {
    {/*.mangled*/ "_Z3fooa", /*from*/ "a", /*to*/ "c", /*expected*/ "_Z3fooc",
     /*expect_error*/ false},
    {/*.mangled*/ "_Z3fooy", /*from*/ "y", /*to*/ "m", /*expected*/ "_Z3foom",
     /*expect_error*/ false},
    {/*.mangled*/ "_Z3foox", /*from*/ "x", /*to*/ "l", /*expected*/ "_Z3fool",
     /*expect_error*/ false},
    {/*.mangled*/ "_Z3baraa", /*from*/ "a", /*to*/ "c", /*expected*/ "_Z3barcc",
     /*expect_error*/ false},
    {/*.mangled*/ "_Z3foov", /*from*/ "x", /*to*/ "l", /*expected*/ "",
     /*expect_error*/ false},
    {/*.mangled*/ "_Z3fooB3Tagv", /*from*/ "Tag", /*to*/ "random",
     /*expected*/ "", /*expect_error*/ false},
    {/*.mangled*/ "_Z3foocc", /*from*/ "a", /*to*/ "c", /*expected*/ "",
     /*expect_error*/ false},
    {/*.mangled*/ "_ZN3fooIaE3barIaEEvaT_", /*from*/ "a", /*to*/ "c",
     /*expected*/ "_ZN3fooIcE3barIcEEvcT_", /*expect_error*/ false},
    {/*.mangled*/ "foo", /*from*/ "x", /*to*/ "l", /*expected*/ "",
     /*expect_error*/ true},
    {/*.mangled*/ "", /*from*/ "x", /*to*/ "l", /*expected*/ "",
     /*expect_error*/ true},
    // FIXME: these two cases are odd behaviours, though not realistic in
    // practice.
    {/*.mangled*/ "_Z3foox", /*from*/ "", /*to*/ "l", /*expected*/ "_Z3foolx",
     /*expect_error*/ false},
    {/*.mangled*/ "_Z3foox", /*from*/ "x", /*to*/ "", /*expected*/ "_Z3foo",
     /*expect_error*/ false}};

TEST_P(ManglingSubstitutorTestFixture, Type) {
  // Tests the CPlusPlusLanguage::SubstituteType_ItaniumMangle API.

  const auto &[mangled, from, to, expected, expect_error] = GetParam();

  auto subst_or_err =
      CPlusPlusLanguage::SubstituteType_ItaniumMangle(mangled, from, to);
  if (expect_error) {
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Failed());
  } else {
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_EQ(*subst_or_err, expected);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ManglingSubstitutorTypeTests, ManglingSubstitutorTestFixture,
    ::testing::ValuesIn(g_mangled_substitutor_type_test_cases));

struct ManglingSubstitutorStructorTestFixture
    : public ::testing::TestWithParam<ManglingSubstitutorTestCase> {};

ManglingSubstitutorTestCase g_mangled_substitutor_structor_test_cases[] = {
    {/*.mangled*/ "_ZN3FooC1Ev", /*from*/ "C1", /*to*/ "C2",
     /*expected*/ "_ZN3FooC2Ev", /*expect_error*/ false},
    {/*.mangled*/ "_ZN3FooC4Ev", /*from*/ "C4", /*to*/ "C2",
     /*expected*/ "_ZN3FooC2Ev", /*expect_error*/ false},
    {/*.mangled*/ "_ZN3FooC2Ev", /*from*/ "C1", /*to*/ "C2", /*expected*/ "",
     /*expect_error*/ false},
    {/*.mangled*/ "_ZN3FooD1Ev", /*from*/ "D1", /*to*/ "D2",
     /*expected*/ "_ZN3FooD2Ev", /*expect_error*/ false},
    {/*.mangled*/ "_ZN3FooD2Ev", /*from*/ "D1", /*to*/ "D2", /*expected*/ "",
     /*expect_error*/ false},
    {/*.mangled*/ "_ZN3FooD4Ev", /*from*/ "D4", /*to*/ "D2",
     /*expected*/ "_ZN3FooD2Ev", /*expect_error*/ false},
    {/*.mangled*/ "_ZN2D12C1C1I2C12D1EE2C12D1", /*from*/ "C1", /*to*/ "C2",
     /*expected*/ "_ZN2D12C1C2I2C12D1EE2C12D1", /*expect_error*/ false},
    {/*.mangled*/ "_ZN2D12C1D1I2C12D1EE2C12D1", /*from*/ "D1", /*to*/ "D2",
     /*expected*/ "_ZN2D12C1D2I2C12D1EE2C12D1", /*expect_error*/ false},
    {/*.mangled*/ "_ZN3FooC6Ev", /*from*/ "D1", /*to*/ "D2", /*expected*/ "",
     /*expect_error*/ true},
    {/*.mangled*/ "_ZN2D12C1B2D1C1I2C1B2C12D1B2D1EE2C1B2C12D1B2D1",
     /*from*/ "C1", /*to*/ "C2",
     /*expected*/ "_ZN2D12C1B2D1C2I2C1B2C12D1B2D1EE2C1B2C12D1B2D1",
     /*expect_error*/ false},
    {/*.mangled*/ "_ZN2D12C1B2D1D1I2C1B2C12D1B2D1EE2C1B2C12D1B2D1",
     /*from*/ "D1", /*to*/ "D2",
     /*expected*/ "_ZN2D12C1B2D1D2I2C1B2C12D1B2D1EE2C1B2C12D1B2D1",
     /*expect_error*/ false},
};

TEST_P(ManglingSubstitutorStructorTestFixture, Structors) {
  // Tests the CPlusPlusLanguage::SubstituteStructor_ItaniumMangle API.

  const auto &[mangled, from, to, expected, expect_error] = GetParam();

  auto subst_or_err =
      CPlusPlusLanguage::SubstituteStructor_ItaniumMangle(mangled, from, to);
  if (expect_error) {
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Failed());
  } else {
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_EQ(*subst_or_err, expected);
  }
}

INSTANTIATE_TEST_SUITE_P(
    ManglingSubstitutorStructorTests, ManglingSubstitutorStructorTestFixture,
    ::testing::ValuesIn(g_mangled_substitutor_structor_test_cases));

TEST(CPlusPlusLanguage, ManglingSubstitutor_StructorAlias) {
  // Tests the CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle API.
  {
    // Invalid mangling.
    auto subst_or_err =
        CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle("Foo");
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Failed());
  }

  {
    // Ctor C1 alias.
    auto subst_or_err =
        CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle(
            "_ZN3FooC1Ev");
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_EQ(*subst_or_err, "_ZN3FooC2Ev");
  }

  {
    // Dtor D1 alias.
    auto subst_or_err =
        CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle(
            "_ZN3FooD1Ev");
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_EQ(*subst_or_err, "_ZN3FooD2Ev");
  }

  {
    // Ctor C2 not aliased.
    auto subst_or_err =
        CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle(
            "_ZN3FooC2Ev");
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_FALSE(*subst_or_err);
  }

  {
    // Dtor D2 not aliased.
    auto subst_or_err =
        CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle(
            "_ZN3FooD2Ev");
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_FALSE(*subst_or_err);
  }

  {
    // Check that ctor variants in other parts of the name don't get replaced.
    auto subst_or_err =
        CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle(
            "_ZN2D12C1B2D1C1I2C1B2C12D1B2D1EE2C1B2C12D1B2D1");
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_EQ(*subst_or_err, "_ZN2D12C1B2D1C2I2C1B2C12D1B2D1EE2C1B2C12D1B2D1");
  }

  {
    // Check that dtor variants in other parts of the name don't get replaced.
    auto subst_or_err =
        CPlusPlusLanguage::SubstituteStructorAliases_ItaniumMangle(
            "_ZN2D12C1B2D1D1I2C1B2C12D1B2D1EE2C1B2C12D1B2D1");
    EXPECT_THAT_EXPECTED(subst_or_err, llvm::Succeeded());
    EXPECT_EQ(*subst_or_err, "_ZN2D12C1B2D1D2I2C1B2C12D1B2D1EE2C1B2C12D1B2D1");
  }
}

TEST(CPlusPlusLanguage, FormatterLanguages) {
  CPlusPlusLanguage language;
  std::vector<lldb::LanguageType> cplusplus = {lldb::eLanguageTypeC_plus_plus};
  for (lldb::LanguageType c_or_cplusplus :
       {lldb::eLanguageTypeC, lldb::eLanguageTypeC89, lldb::eLanguageTypeC99,
        lldb::eLanguageTypeC11, lldb::eLanguageTypeC_plus_plus,
        lldb::eLanguageTypeC_plus_plus_03, lldb::eLanguageTypeC_plus_plus_11,
        lldb::eLanguageTypeC_plus_plus_14})
    EXPECT_EQ(language.GetFormatterLanguages(c_or_cplusplus), cplusplus);

  EXPECT_TRUE(language.GetFormatterLanguages(lldb::eLanguageTypeObjC).empty());
  EXPECT_TRUE(language.GetFormatterLanguages(lldb::eLanguageTypeObjC_plus_plus)
                  .empty());
}

TEST(CPlusPlusLanguage, IsCategoryApplicable) {
  CPlusPlusLanguage language;
  for (lldb::LanguageType c_or_cplusplus :
       {lldb::eLanguageTypeC89, lldb::eLanguageTypeC, lldb::eLanguageTypeC99,
        lldb::eLanguageTypeC_plus_plus})
    EXPECT_TRUE(language.IsCategoryApplicable(lldb::eLanguageTypeC_plus_plus,
                                              c_or_cplusplus));
  EXPECT_FALSE(language.IsCategoryApplicable(lldb::eLanguageTypeC_plus_plus,
                                             lldb::eLanguageTypeObjC));

  // A category for a specific version of C++ only applies to its own values.
  EXPECT_TRUE(language.IsCategoryApplicable(lldb::eLanguageTypeC_plus_plus_11,
                                            lldb::eLanguageTypeC_plus_plus_11));
  EXPECT_FALSE(language.IsCategoryApplicable(lldb::eLanguageTypeC_plus_plus_11,
                                             lldb::eLanguageTypeC_plus_plus));
}

TEST(CPlusPlusLanguage, ExpressionOptions) {
  std::unique_ptr<OptionGroupLanguageExpression> options =
      CPlusPlusLanguage().CreateExpressionOptions();
  ASSERT_TRUE(options);
  llvm::ArrayRef<OptionDefinition> definitions = options->GetDefinitions();
  ASSERT_EQ(definitions.size(), 1u);
  EXPECT_STREQ(definitions[0].long_option, "c++-ignore-context-qualifiers");

  EvaluateExpressionOptions expression_options;
  options->OptionParsingStarting(nullptr);
  options->Apply(expression_options);
  EXPECT_FALSE(expression_options.GetCppIgnoreContextQualifiers());

  ASSERT_TRUE(options->SetOptionValue(0, "", nullptr).Success());
  options->Apply(expression_options);
  EXPECT_TRUE(expression_options.GetCppIgnoreContextQualifiers());
}
