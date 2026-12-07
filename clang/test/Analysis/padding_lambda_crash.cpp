// RUN: %clang_analyze_cc1 -std=c++20 -analyzer-checker=optin.performance -verify %s

// expected-no-diagnostics

// 'PaddingChecker' used to crash here: the lambda in the noexcept specifier of
// an abbreviated function template was not marked dependent, so the checker
// tried to compute the layout of its dependent capture field. See #232874.
// See #232874 and #233102.
void GH232874(auto&& fn) noexcept(noexcept([_ = fn] {})) {}
