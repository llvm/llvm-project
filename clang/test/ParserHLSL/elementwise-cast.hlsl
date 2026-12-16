// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -std=hlsl202x -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple spirv-unknown-vulkan-library -std=hlsl202x -fsyntax-only -verify %s
// RUN: %clang_cc1 -x c++ -DNOT_HLSL -fsyntax-only -verify=cpp %s

#ifdef NOT_HLSL
// cpp-no-diagnostics
#if __has_builtin(__builtin_elementwise_cast)
#error __builtin_elementwise_cast must only be available in HLSL
#endif
int __builtin_elementwise_cast(int value) { return value; }
#else

#if !__has_builtin(__builtin_elementwise_cast)
#error __builtin_elementwise_cast must be available in HLSL
#endif

float valid(int value) {
  return __builtin_elementwise_cast(float, value) + 1.0f;
}

void malformed(int value) {
  __builtin_elementwise_cast; // expected-error {{expected '(' after '__builtin_elementwise_cast'}}
  __builtin_elementwise_cast(float value); // expected-error {{expected ','}}
  __builtin_elementwise_cast(value, value); // expected-error {{type name requires a specifier or qualifier}} expected-error {{expected ','}}
  __builtin_elementwise_cast(float, ); // expected-error {{expected expression}}
  __builtin_elementwise_cast(float, value; // expected-error {{expected ')'}} expected-note {{to match this '('}}
}

#endif
