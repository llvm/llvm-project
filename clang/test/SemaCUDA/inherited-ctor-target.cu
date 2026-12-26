// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fsyntax-only -verify=host %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -fcuda-is-device -std=c++17 -fsyntax-only -verify=device %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -std=c++17 -fsyntax-only -verify=device %s

// host-no-diagnostics

#include "Inputs/cuda.h"

struct Base {
  __host__ __device__ Base(int) {}
  Base &operator=(const Base &);
};

struct Derived : Base {
  using Base::Base;
};

// The inherited constructor calls Base(int).
__device__ void test() { Derived d(1); }

struct HostMember {
  HostMember() {}
};

struct WithHostMember : Derived {
  using Derived::Derived; // device-note {{'Base' declared here}}
  HostMember member;
};

void testHost() { WithHostMember d(1); }

// The default constructor of the additional member restricts construction.
__device__ void testDevice() {
  WithHostMember d(1); // device-error {{reference to __host__ function 'Base' in __device__ function}}
}
