// RUN: %clang_cc1 -finclude-default-header -triple dxil-pc-shadermodel6.6-library -std=hlsl202x %s -verify
// RUN: %clang_cc1 -finclude-default-header -triple dxil-pc-shadermodel6.6-library -std=hlsl202x -fexperimental-new-constant-interpreter %s -verify

// expected-no-diagnostics

using namespace hlsl;

// Because asuint should be constant evaluated, all the static asserts below
// should work!
void ConstExprTest() {
  static_assert(asuint(1) == 1u, "One");
  static_assert(asuint(2.xxx).y == 2u, "Two");
}
