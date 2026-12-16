// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x cuda -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -x cuda -fcuda-is-device -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x hip -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -x hip -fcuda-is-device -fgpu-exclude-wrong-side-overloads -std=c++20 -fsyntax-only -verify %s

#include "Inputs/cuda.h"

struct Base {
  void f(int);
  void f(double); // expected-note 2 {{candidate function}}
};

struct Derived : Base {
  using Base::f;
  void f(int) = delete; // expected-note {{candidate function has been explicitly deleted}}
};

void use(Derived &d) {
  d.f(0.5);
  d.f(0); // expected-error {{call to deleted member function 'f'}}
}

template <class T> struct DerivedTemplate : T {
  void f(int) = delete; // expected-note {{candidate function has been explicitly deleted}}
  using T::f;
};

void use(DerivedTemplate<Base> &d) {
  d.f(0); // expected-error {{call to deleted member function 'f'}}
}

// A different explicit target keeps the base overload available.
struct DeviceDerived : Base {
  using Base::f;
  __device__ int f(int);
};

void use_host(DeviceDerived &d) { return d.f(0); }
__device__ int use_device(DeviceDerived &d) { return d.f(0); }

// A bare deleted exact match remains a candidate on the device.
__device__ int pick(long); // expected-note {{candidate function}}
int pick(int) = delete; // expected-note {{candidate function has been explicitly deleted}}
__device__ int call_pick() { return pick(0); } // expected-error {{call to deleted function 'pick'}}

// Explicit execution spaces do not remove a deleted candidate from a
// comparison of distinct signatures.
__device__ int pick_on_device(long); // expected-note 2 {{candidate function}}
__host__ int pick_on_device(long long) = delete; // expected-note 2 {{candidate function has been explicitly deleted}}
__device__ void call_device_overload() {
  pick_on_device(0L);
  pick_on_device(0);   // expected-error {{call to 'pick_on_device' is ambiguous}}
  pick_on_device(0LL); // expected-error {{call to deleted function 'pick_on_device'}}
}

__host__ int pick_on_host(long);
__device__ int pick_on_host(long long) = delete;
template <class T> __host__ constexpr bool host_pick(T x) {
  return requires { pick_on_host(x); };
}
__host__ void call_host_overload() {
  static_assert(host_pick(0L));
  static_assert(!host_pick(0));
  static_assert(!host_pick(0LL));
}

// A bare deletion redeclares as host. A distinct device overload with
// the same signature is still callable, in either declaration order.
void repeated(int) = delete;
void repeated(int); // expected-note {{candidate function has been explicitly deleted}}
__device__ int repeated(int); // expected-note {{candidate function not viable}}
__device__ int reversed(int);
void reversed(int) = delete;
__device__ int use_pairs() { return repeated(1) + reversed(1); }
void use_pair_on_host() {
  repeated(1); // expected-error {{call to deleted function 'repeated'}}
}

__host__ int separate(int);
__device__ int separate(int) = delete;
int use_separate() { return separate(1); }

// Distinct signatures with equally ranked conversions remain ambiguous,
// even when the live overload is device-only. An exact live match wins.
__device__ int ranked(long);
int ranked(long long) = delete;
template <class T> __device__ constexpr bool can_rank(T x) {
  return requires { ranked(x); };
}
__device__ void test_ranking() {
  static_assert(can_rank(0L));
  static_assert(!can_rank(0));
  static_assert(!can_rank(0LL));
}

// If the base has separate functions for the same signature, the device
// overload remains available. The host call selects the deleted member.
struct Split {
  __host__ void f(int);
  __device__ int f(int); // expected-note {{candidate function not viable}}
};
struct DeleteHost : Split {
  using Split::f;
  void f(int) = delete; // expected-note {{candidate function has been explicitly deleted}}
};
void split_host(DeleteHost &d) { d.f(0); } // expected-error {{call to deleted member function 'f'}}
__device__ int split_device(DeleteHost &d) { return d.f(0); }

// The constexpr base member is implicitly host/device. A bare deletion hides
// it on both sides. An explicit host deletion leaves it usable on the device.
struct Dual {
  constexpr int g(int) { return 1; } // expected-note {{candidate function}}
};
struct DeleteBoth : Dual {
  using Dual::g;
  int g(int) = delete; // expected-note 2 {{'g' has been explicitly marked deleted here}}
};
void dual_host(DeleteBoth &d) { d.g(0); } // expected-error {{attempt to use a deleted function}}
__device__ void dual_device(DeleteBoth &d) { d.g(0); } // expected-error {{attempt to use a deleted function}}

struct DeleteHostOnly : Dual {
  using Dual::g;
  __host__ int g(int) = delete; // expected-note {{candidate function has been explicitly deleted}}
};
void only_host(DeleteHostOnly &d) { d.g(0); } // expected-error {{call to deleted member function 'g'}}
__device__ int still_device(DeleteHostOnly &d) { return d.g(0); }

// A constexpr declaration already has a host/device target independently of
// deletion, just like an explicitly host/device declaration. The separate
// host-only base overload still wins on the host.
struct HostValue {
  int value(int);
};
template <class T> struct DualValue : T {
  constexpr int value(int) = delete;
  using T::value;
};
int use_host_value(DualValue<HostValue> &v) { return v.value(0); }

// Deleted candidates also affect requires-expressions on the device.
struct BothRefs {
  __host__ __device__ operator int &();
  __host__ __device__ operator int &&();
};
template <class R> struct AcceptRef {
  __host__ __device__ static void bind(R &);
  static void bind(R &&) = delete;
};
template <class T> __device__ constexpr bool acceptsRef() {
  return requires(T x) { AcceptRef<int>::bind(x); };
}

namespace adl {
struct Iterator {};
template <class T> __host__ __device__ void swap(T, T);
} // namespace adl

namespace device_adl {
struct Iterator {};
template <class T> __device__ void swap(T, T);
} // namespace device_adl

namespace lookup {
template <class T> void swap(T, T) = delete;
template <class T> __device__ constexpr bool hasSwap() {
  return requires(T x) { swap(x, x); };
}
} // namespace lookup

__device__ void test_guards() {
  static_assert(acceptsRef<int>());
  static_assert(!acceptsRef<BothRefs>());
  static_assert(!lookup::hasSwap<adl::Iterator>());
  static_assert(!lookup::hasSwap<device_adl::Iterator>());
}

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
static_assert(!acceptsRef<BothRefs>());
#endif

// From a dual-target caller, both overloads must participate in both
// passes, including when wrong-side overloads are excluded early.
__host__ int both(long);
__device__ int both(long);
__host__ int both(long long) = delete;
template <class T> __host__ __device__ constexpr bool can_call_both(T x) {
  return requires { both(x); };
}
__host__ __device__ void dual_check() {
  static_assert(can_call_both(0L));
  static_assert(!can_call_both(0));
  static_assert(!can_call_both(0LL));
}

// A deleted template can block ADL even with an explicit host target.
namespace host_guard {
template <class T> __host__ void swap(T, T) = delete;
template <class T> __device__ constexpr bool hasSwap() {
  return requires(T x) { swap(x, x); };
}
__device__ void check() {
  static_assert(!hasSwap<adl::Iterator>());
  static_assert(!hasSwap<device_adl::Iterator>());
}
} // namespace host_guard

// Preserve the inherited constructor's inferred target.
struct Storage {
  Storage &operator=(const Storage &) = delete; // expected-note {{'operator=' has been explicitly marked deleted here}}
  __host__ __device__ Storage(int) {}
};
struct Counter : Storage {
  using Storage::Storage;
};
__host__ __device__ void construct() { Counter c(1); }

// The implicitly deleted copy assignment is still a device candidate
// and wins over the assignment template.
struct Assign : Storage { // expected-note {{base class 'Storage' has a deleted copy assignment operator}}
  template <class T> __device__ void operator=(const T &);
};
__device__ void assign(Assign &x, const Assign &y) {
  x = 0;
  x = y; // expected-error {{copy assignment operator is implicitly deleted}}
}

// Device deallocation lookup must prefer the deleted unsized overload.
struct UnsizedDeleted {
  void operator delete(void *) = delete; // expected-note {{'operator delete' has been explicitly marked deleted here}}
  __device__ void operator delete(void *, size_t);
};
__device__ void destroy(UnsizedDeleted *p) {
  delete p; // expected-error {{attempt to use a deleted function}}
}

struct VirtualBase {
  __host__ virtual void f(int) = delete;
};

template <class T> struct VirtualDerived : VirtualBase {
  void f(T) override = delete;
};
template struct VirtualDerived<int>;

struct BareVirtualBase {
  virtual void f() = delete;
};
struct ExplicitHostVirtual : BareVirtualBase {
  __host__ void f() override = delete;
};

struct DualVirtualBase {
  __host__ __device__ virtual void f() = delete; // expected-note {{hidden overloaded virtual function}}
};
struct HostVirtual : DualVirtualBase {
  void f() override = delete; // expected-error {{non-virtual member function marked 'override' hides virtual member function}}
};
struct DualVirtual : DualVirtualBase {
  __host__ __device__ void f() override = delete;
};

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
