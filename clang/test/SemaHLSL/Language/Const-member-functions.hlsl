// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2017 -fsyntax-only -verify=expected,hlsl2017 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2018 -fsyntax-only -verify=expected,hlsl2018 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2021 -finclude-default-header -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl202x -Werror=hlsl-202x-extensions -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl202y -Werror=hlsl-202x-extensions -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2021 -Wno-hlsl-202x-extensions -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.3-library -std=hlsl2021 -Werror=hlsl-202x-extensions -fsyntax-only -verify=strict %s
// RUN: %clang_cc1 -x c++ -std=c++11 -fsyntax-only -verify=available %s

// available-no-diagnostics
// hlsl2017-warning@*{{support for HLSL language version hlsl2017 is incomplete, recommend using hlsl202x instead}}
// hlsl2018-warning@*{{support for HLSL language version hlsl2018 is incomplete, recommend using hlsl202x instead}}

struct S {
  int Value;

  // expected-warning@+2{{const-qualified non-static member functions are an HLSL 202x extension}}
  // strict-error@+1{{const-qualified non-static member functions are an HLSL 202x extension}}
  int get() const { return Value; }

  // expected-warning@+2{{const-qualified non-static member functions are an HLSL 202x extension}}
  // strict-error@+1{{const-qualified non-static member functions are an HLSL 202x extension}}
  int declared() const;

  int get() { return Value; }
  static int staticMethod() { return 0; }
  const int constReturn() { return Value; }
};

// expected-warning@+2{{const-qualified non-static member functions are an HLSL 202x extension}}
// strict-error@+1{{const-qualified non-static member functions are an HLSL 202x extension}}
int S::declared() const { return Value; }

template<typename T>
struct Container {
  T Value;

  // expected-warning@+2{{const-qualified non-static member functions are an HLSL 202x extension}}
  // strict-error@+1{{const-qualified non-static member functions are an HLSL 202x extension}}
  T get() const { return Value; }
};

const int freeFunction() { return 0; }

int useTemplates() {
  Container<int> Ints = {1};
  Container<float> Floats = {2.0};
  return Ints.get() + (int)Floats.get();
}
