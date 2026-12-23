// RUN: %clang_cc1 -std=c++11 -fsyntax-only -verify %s

#include "Inputs/cuda.h"

__device__ void callee();

// TODO: Probably should support as a callsite attribute
__device__  void callsite() {
  [[clang::amdgpu_no_early_exit_hint]] callee(); // expected-error {{'clang::amdgpu_no_early_exit_hint' attribute cannot be applied to a statement}}
  [[clang::amdgpu_no_dispatch_ahead]] callee(); // expected-error {{'clang::amdgpu_no_dispatch_ahead' attribute cannot be applied to a statement}}
}

struct Foo {
  int x [[clang::amdgpu_no_early_exit_hint]]; // expected-error {{'clang::amdgpu_no_early_exit_hint' attribute only applies to functions}}
  int y [[clang::amdgpu_no_dispatch_ahead]]; // expected-error {{'clang::amdgpu_no_dispatch_ahead' attribute only applies to functions}}
};

[[clang::amdgpu_no_early_exit_hint]]
[[clang::amdgpu_no_dispatch_ahead]]
__device__ void extern_decl();

[[clang::amdgpu_no_early_exit_hint]] [[clang::amdgpu_no_dispatch_ahead]]
__device__ void func_def() { }
