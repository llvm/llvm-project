// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2017 -fsyntax-only %s -verify=expected,hlsl2017
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2018 -fsyntax-only %s -verify=expected,hlsl2018
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2021 -fsyntax-only %s -verify
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl202x -fsyntax-only %s -verify=available
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl202y -fsyntax-only %s -verify=available
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2021 -Wno-hlsl-202x-extensions -fsyntax-only %s -verify=available

// available-no-diagnostics
// hlsl2017-warning@*{{support for HLSL language version hlsl2017 is incomplete, recommend using hlsl202x instead}}
// hlsl2018-warning@*{{support for HLSL language version hlsl2018 is incomplete, recommend using hlsl202x instead}}

// expected-warning@+1{{'constexpr' specifier is an HLSL 202x extension}}
constexpr int global = 1;

// expected-warning@+1{{'constexpr' specifier is an HLSL 202x extension}}
constexpr int identity(int value) {
  return value;
}

void test() {
  // expected-warning@+1{{'constexpr' specifier is an HLSL 202x extension}}
  constexpr int local = identity(global);
}

template <typename T> struct Wrapper {
  // expected-warning@+1{{'constexpr' specifier is an HLSL 202x extension}}
  static constexpr int value = 2;
};
