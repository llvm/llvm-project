// RUN: %clang_cc1 -triple x86_64-linux-gnu -fms-extensions -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-windows-msvc -fms-extensions -fsyntax-only -verify %s

// Don't try to mangle an invalid function for __FUNCDNAME__.

namespace GH249211 {
struct S {};
~S() { // expected-error {{destructor must be a non-static member function}}
  (void)__FUNCDNAME__;
}
} // namespace GH249211
