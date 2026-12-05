// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2017 -fsyntax-only -verify=expected,hlsl2017 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2018 -fsyntax-only -verify=expected,hlsl2018 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2021 -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl202x -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl202y -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2021 -Wno-hlsl-202x-extensions -fsyntax-only -verify=available %s

// available-no-diagnostics

// hlsl2017-warning@*{{support for HLSL language version hlsl2017 is incomplete, recommend using hlsl202x instead}}
// hlsl2018-warning@*{{support for HLSL language version hlsl2018 is incomplete, recommend using hlsl202x instead}}

static_assert(sizeof(float) == 4, "float must be 32 bits");
// expected-warning@-1{{'static_assert' declarations are an HLSL 202x extension}}

struct S {
  static_assert(sizeof(int) == 4, "int must be 32 bits");
  // expected-warning@-1{{'static_assert' declarations are an HLSL 202x extension}}
};

void foo() {
  static_assert(true, "true is true");
  // expected-warning@-1{{'static_assert' declarations are an HLSL 202x extension}}
}
