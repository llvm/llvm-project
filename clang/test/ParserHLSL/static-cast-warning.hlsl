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

int convert(float value) {
  return static_cast<int>(value); // expected-warning {{'static_cast' is an HLSL 202x extension}}
}

template <typename T> T convert_template(float value) {
  return static_cast<T>(value); // expected-warning {{'static_cast' is an HLSL 202x extension}}
}

int instantiate(float value) {
  return convert_template<int>(value);
}
