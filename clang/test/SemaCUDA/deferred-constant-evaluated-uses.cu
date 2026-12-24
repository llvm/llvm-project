// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -fcuda-is-device -x cuda -std=c++20 -fsyntax-only -verify=expected,cuda %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -target-cpu gfx906 -aux-triple x86_64-unknown-linux-gnu \
// RUN:   -fcuda-is-device -x hip -std=c++20 -fsyntax-only -verify %s

// Functions used only in constant evaluation are not diagnosed.

#include "Inputs/cuda.h"

void host_fn(); // expected-note 4 {{'host_fn' declared here}}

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
  constexpr auto fp = &cp;
  return fp(b); // expected-note {{called by 'constexpr_pointer'}}
}
__device__ int consteval_pointer(bool b) {
  return get_cp()(b); // expected-note {{called by 'consteval_pointer'}}
}
__device__ int global_constexpr_pointer(bool b) {
  return global_cp(b); // expected-note {{called by 'global_constexpr_pointer'}}
}
__device__ int pointer_in_struct(bool b) {
  constexpr HoldsPointer h{&cp};
  return h.fp(b); // expected-note {{called by 'pointer_in_struct'}}
}

constexpr int (*table[])(bool) = {&cr, &cp};
constexpr const HoldsPointer holder{&cp};
constexpr const HoldsPointer *holder_ptr = &holder;
union PointerUnion {
  int (*fp)(bool);
  int i;
};
__device__ int pointer_in_array(bool b) {
  return table[1](b); // expected-note 2 {{called by 'pointer_in_array'}}
}
__device__ int pointer_to_constant_var(bool b) {
  return holder_ptr->fp(b); // expected-note {{called by 'pointer_to_constant_var'}}
}
__device__ int pointer_in_union(bool b) {
  constexpr PointerUnion u{&cp};
  return u.fp(b); // expected-note {{called by 'pointer_in_union'}}
}

struct WithMember {
  constexpr int mf(bool b) const {
    if (b)
      host_fn(); // expected-error {{reference to __host__ function 'host_fn' in __host__ __device__ function}}
    return 5;
  }
};
__device__ int unused_pointer() {
  constexpr auto fp = &cp;
  return 0;
}

__device__ int member_pointer(bool b) {
  constexpr auto mp = &WithMember::mf;
  return (WithMember{}.*mp)(b); // expected-note {{called by 'member_pointer'}}
}

__device__ int backing;
constexpr int vb(bool b) {
  if (b)
    host_fn(); // expected-error {{reference to __host__ function 'host_fn' in __host__ __device__ function}}
  return 4;
}
__host__ __device__ void vla_bound(bool b) { // expected-note {{declared here}}
  // cuda-error@+4 {{cannot use variable-length arrays in __host__ __device__ functions}}
  // expected-warning@+3 {{variable length arrays in C++ are a Clang extension}}
  // expected-note@+2 {{function parameter 'b' with unknown value cannot be used in a constant expression}}
  // expected-note@+1 {{called by 'vla_bound'}}
  int &ref = backing, arr[vb(b)];
  (void)ref;
  (void)arr;
}
__global__ void vla_kernel() {
  vla_bound(true); // expected-note {{which is called by 'vla_kernel'}}
}
