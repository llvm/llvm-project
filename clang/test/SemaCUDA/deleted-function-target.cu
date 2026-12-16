// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x cuda -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -x cuda -fcuda-is-device -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x hip -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -std=c++20 -fsyntax-only -verify %s

#include "Inputs/cuda.h"

struct Base {
  void f(int);
};

struct Derived : Base {
  using Base::f;
  void f(int) = delete; // expected-note {{'f' has been explicitly marked deleted here}}
};

void use(Derived &d) {
  d.f(0); // expected-error {{attempt to use a deleted function}}
}

template <class T> struct DerivedTemplate : T {
  void f(int) = delete; // expected-note {{'f' has been explicitly marked deleted here}}
  using T::f;
};

void use(DerivedTemplate<Base> &d) {
  d.f(0); // expected-error {{attempt to use a deleted function}}
}

// A different explicit target keeps the base overload available.
struct DeviceDerived : Base {
  using Base::f;
  __device__ int f(int);
};

void use_host(DeviceDerived &d) { return d.f(0); }
__device__ int use_device(DeviceDerived &d) { return d.f(0); }

// The deleted exact match is host-only. Device code can call pick(long).
__device__ int pick(long);
int pick(int) = delete;
__device__ int call_pick() { return pick(0); }

struct VirtualBase {
  __host__ virtual void f(int) = delete;
};

template <class T> struct VirtualDerived : VirtualBase {
  void f(T) override = delete;
};
template struct VirtualDerived<int>;

// The signatures match after substitution. The defaulted copy constructor
// has an implicit host/device target when the declarations are compared.
template <class T> struct X {
  __device__ X(const typename T::Self &); // expected-note {{previous declaration is here}}
  X(const X &) = default; // expected-error {{__host__ __device__ function 'X' cannot overload __device__ function 'X'}}
};
struct Traits {
  using Self = X<Traits>;
};
template struct X<Traits>; // expected-note {{in instantiation of template class}}
