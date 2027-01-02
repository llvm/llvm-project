// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2017 -fsyntax-only -verify=expected,hlsl2017 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2018 -fsyntax-only -verify=expected,hlsl2018 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2021 -finclude-default-header -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl202x -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl202y -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2021 -Wno-hlsl-202x-extensions -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -x c++ -std=c++11 -fsyntax-only -verify=available %s

// available-no-diagnostics
// hlsl2017-warning@*{{support for HLSL language version hlsl2017 is incomplete, recommend using hlsl202x instead}}
// hlsl2018-warning@*{{support for HLSL language version hlsl2018 is incomplete, recommend using hlsl202x instead}}

struct Intensity {
  float Value;

  // expected-warning@+1{{user-defined conversions are an HLSL 202x extension}}
  operator float() { return Value; }

  // expected-warning@+1{{user-defined conversions are an HLSL 202x extension}}
  explicit operator int() { return (int)Value; }

  // expected-warning@+1{{user-defined conversions are an HLSL 202x extension}}
  operator bool();

  float get() { return Value; }
};

// expected-warning@+1{{user-defined conversions are an HLSL 202x extension}}
Intensity::operator bool() { return Value != 0; }

template <typename T> struct Wrapper {
  T Value;

  // expected-warning@+1{{user-defined conversions are an HLSL 202x extension}}
  operator T() { return Value; }
};

int useConversions(Intensity Value) {
  float FloatValue = (float)Value;
  int IntValue = (int)Value;
  bool Nonzero = (bool)Value;
  return (int)FloatValue + IntValue + (int)Nonzero;
}

int useTemplates() {
  Wrapper<int> Ints = {1};
  Wrapper<float> Floats = {2.0f};
  return (int)Ints + (int)(float)Floats;
}
