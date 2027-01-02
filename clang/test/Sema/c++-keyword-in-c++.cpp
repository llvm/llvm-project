// RUN: %clang_cc1 -fsyntax-only -verify -Wc++-keyword -std=c++20 -fno-char8_t -DCHAR8 %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wc++-keyword -fno-operator-names -DOPERATOR_NAMES %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wc++-keyword -fno-wchar -DWCHAR %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wc++-keyword -fms-compatibility -fms-compatibility-version=18 -DCHAR16 %s
// RUN: %clang_cc1 -fsyntax-only -verify -Wc++-keyword -x hlsl -triple dxil-pc-shadermodel6.3-library -DVOLATILE %s

#if defined(CHAR8)
int char8_t;  // expected-warning {{identifier 'char8_t' conflicts with a C++ keyword}}
#elif defined(OPERATOR_NAMES)
int and_eq;   // expected-warning {{identifier 'and_eq' conflicts with a C++ keyword}}
#elif defined(WCHAR)
int wchar_t;  // expected-warning {{identifier 'wchar_t' conflicts with a C++ keyword}}
#elif defined(CHAR16)
int char16_t; // expected-warning {{identifier 'char16_t' conflicts with a C++ keyword}}
#elif defined(VOLATILE)
int volatile; // expected-warning {{identifier 'volatile' conflicts with a C++ keyword}}
#endif
