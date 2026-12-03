// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2017 -fsyntax-only -verify=expected,hlsl2017 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2018 -fsyntax-only -verify=expected,hlsl2018 %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2021 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl202x -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl202y -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2021 -Wno-hlsl-202x-extensions -fsyntax-only -verify=available %s
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.0-library -std=hlsl2021 -Wno-hlsl-extensions -fsyntax-only -verify=available %s

// available-no-diagnostics
// hlsl2017-warning@*{{support for HLSL language version hlsl2017 is incomplete, recommend using hlsl202x instead}}
// hlsl2018-warning@*{{support for HLSL language version hlsl2018 is incomplete, recommend using hlsl202x instead}}

template<typename... Ts> // expected-warning {{variadic templates are an HLSL 202x extension}}
struct Types {};

template<int... Ns> // expected-warning {{variadic templates are an HLSL 202x extension}}
struct Values {};

template<template<typename> class... Cs> // expected-warning {{variadic templates are an HLSL 202x extension}}
struct Templates {};

template<typename T>
struct Single {};

template<typename... Ts> // expected-warning {{variadic templates are an HLSL 202x extension}}
void variadic(Ts... args) {}

template<typename... Ts, Ts... Ns> // expected-warning 2 {{variadic templates are an HLSL 202x extension}}
void dependent();

Types<int, float> types;
Values<1, 2> values;
Templates<Single> templates;

void use() {
  variadic(1, 2.0f);
}
