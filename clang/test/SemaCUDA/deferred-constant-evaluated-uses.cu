// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -fcuda-is-device -x cuda -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx906 -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -fcuda-is-device -x hip -std=c++20 -fsyntax-only -verify %s

// Functions used only in constant evaluation are not diagnosed.

#include "Inputs/cuda.h"

void host_fn(); // expected-note 2 {{'host_fn' declared here}}

constexpr int cf(bool b) {
  if (b)
    host_fn();
  return 1;
}

__device__ int constexpr_var_init() {
  constexpr int v = cf(false);
  return v;
}
__device__ int case_label(int x) {
  switch (x) {
  case cf(false):
    return 1;
  }
  return 0;
}

constexpr int cr(bool b) {
  if (b)
    host_fn(); // expected-error {{reference to __host__ function 'host_fn' in __host__ __device__ function}}
  return 2;
}
__device__ int runtime_call(bool b) {
  return cr(b); // expected-note {{called by 'runtime_call'}}
}

constexpr int cp(bool b) {
  if (b)
    host_fn(); // expected-error {{reference to __host__ function 'host_fn' in __host__ __device__ function}}
  return 3;
}
consteval auto get_cp() { return &cp; }
constexpr auto global_cp = &cp;
struct HoldsPointer {
  int (*fp)(bool);
};

__device__ int constexpr_pointer(bool b) {
  constexpr auto fp = &cp; // expected-note {{called by 'constexpr_pointer'}}
  return fp(b);
}
__device__ int consteval_pointer(bool b) {
  return get_cp()(b); // expected-note {{called by 'consteval_pointer'}}
}
__device__ int global_constexpr_pointer(bool b) {
  return global_cp(b); // expected-note {{called by 'global_constexpr_pointer'}}
}
__device__ int pointer_in_struct(bool b) {
  constexpr HoldsPointer h{&cp}; // expected-note {{called by 'pointer_in_struct'}}
  return h.fp(b);
}
