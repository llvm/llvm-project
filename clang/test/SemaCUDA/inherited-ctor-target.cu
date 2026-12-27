// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c++17 -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -fcuda-is-device -std=c++17 -fsyntax-only -verify=expected,device %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x hip -std=c++17 -fsyntax-only -verify=expected %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -std=c++17 -fsyntax-only -verify=expected,device %s

#include "Inputs/cuda.h"

struct Base {
  __host__ Base() {}
  __host__ __device__ Base(int) {}
  Base &operator=(const Base &);
};

struct Derived : Base {
  using Base::Base;
};

// Base(int) is host/device even though Base() and operator= are host-only.
__host__ __device__ void test() { Derived d(1); }

struct HostMember {
  HostMember() {}
};

struct WithHostMember : Derived {
  using Derived::Derived; // device-note {{'Base' declared here}}
  HostMember member;
};

struct WithHostBase : Base, HostMember {
  using Base::Base; // device-note {{'Base' declared here}}
};

void testHost() {
  WithHostMember m(1);
  WithHostBase b(1);
}

__device__ void testDevice() {
  WithHostMember m(1); // device-error {{reference to __host__ function 'Base' in __device__ function}}
  WithHostBase b(1);   // device-error {{reference to __host__ function 'Base' in __device__ function}}
}

struct DeviceBase {
  __host__ DeviceBase() {}
  __device__ DeviceBase(int) {} // expected-note {{candidate inherited constructor not viable: call to __device__ function from __host__ function}}
  DeviceBase &operator=(const DeviceBase &);
};

// expected-note@+3 {{candidate constructor (the implicit copy constructor) not viable}}
// expected-note@+2 {{candidate constructor (the implicit move constructor) not viable}}
// expected-note@+1 {{candidate constructor (the implicit default constructor) not viable}}
struct DeviceDerived : DeviceBase {
  using DeviceBase::DeviceBase;
};

void testDeviceCtorOnHost() {
  DeviceDerived d(1); // expected-error {{no matching constructor for initialization of 'DeviceDerived'}}
}

__device__ void testDeviceCtor() { DeviceDerived d(1); }

struct WithCollision : DeviceBase { // expected-note {{inherited constructor inferred target collision: call to both __device__ and __host__ members}}
  using DeviceBase::DeviceBase;
  HostMember member;
};

__device__ void testCollision() {
  WithCollision d(1); // expected-error {{constructor inherited by 'WithCollision' from base class 'DeviceBase' is implicitly deleted}}
}

struct VirtualBase {
  __host__ VirtualBase() {}
  __device__ VirtualBase(const int &) {}
};

struct DeviceMember {
  __device__ DeviceMember() {}
};

struct WithVirtualBase : virtual VirtualBase {
  using VirtualBase::VirtualBase;
  DeviceMember member;
};

__device__ void testVirtualBase() {
  const int value = 1;
  WithVirtualBase d(value);
}

struct MemberWithInitializer {
  __host__ MemberWithInitializer() {}
  __device__ MemberWithInitializer(int) {}
};

struct WithInitializer : DeviceBase {
  using DeviceBase::DeviceBase;
  MemberWithInitializer member = MemberWithInitializer(1);
};

__device__ void testInitializer() { WithInitializer d(1); }

struct DeviceDefaultBase {
  __device__ DeviceDefaultBase() {}
};

struct DefaultWithInitializer : DeviceDefaultBase {
  MemberWithInitializer member = MemberWithInitializer(1);
};

__device__ void testDefaultInitializer() { DefaultWithInitializer d; }
