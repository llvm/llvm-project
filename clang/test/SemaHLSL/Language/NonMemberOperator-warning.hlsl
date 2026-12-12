// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -x hlsl -std=hlsl2017 -fsyntax-only %s -verify=expected,hlsl2017
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -x hlsl -std=hlsl2018 -fsyntax-only %s -verify=expected,hlsl2018
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -x hlsl -std=hlsl2021 -fsyntax-only %s -verify
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -x hlsl -std=hlsl202x -fsyntax-only %s -verify=available
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -x hlsl -std=hlsl202y -fsyntax-only %s -verify=available
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -x hlsl -std=hlsl2021 -Wno-hlsl-202x-extensions -fsyntax-only %s -verify=available
// RUN: %clang_cc1 -x c++ -std=c++11 -fsyntax-only %s -verify=available

// available-no-diagnostics
// hlsl2017-warning@*{{support for HLSL language version hlsl2017 is incomplete, recommend using hlsl202x instead}}
// hlsl2018-warning@*{{support for HLSL language version hlsl2018 is incomplete, recommend using hlsl202x instead}}

struct Number {
  int value;
  Number operator-(Number other);
  bool operator!() { return !value; }
};

Number operator+(Number lhs, Number rhs); // expected-warning {{non-member operator overloading is an HLSL 202x extension}}

Number operator+(Number lhs, Number rhs) { // expected-warning {{non-member operator overloading is an HLSL 202x extension}}
  return lhs;
}

Number operator-(Number value) { // expected-warning {{non-member operator overloading is an HLSL 202x extension}}
  return value;
}

template <typename T>
Number operator*(Number lhs, T rhs) { // expected-warning {{non-member operator overloading is an HLSL 202x extension}}
  return lhs;
}

Number use_operators(Number lhs, Number rhs) {
  Number sum = lhs + rhs;
  Number negated = -sum;
  return negated * 2;
}
