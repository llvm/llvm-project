// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -x cuda -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -x cuda -fcuda-is-device -std=c++20 -fsyntax-only -verify %s
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -x cuda -fcuda-is-device -fgpu-exclude-wrong-side-overloads -std=c++20 -fsyntax-only -verify %s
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

// Deletion does not extend an explicit target to the opposite side.
__device__ int pick_on_device(long);
__host__ int pick_on_device(int) = delete;
__device__ int call_device_overload() { return pick_on_device(0); }

__host__ int pick_on_host(long);
__device__ int pick_on_host(int) = delete;
__host__ int call_host_overload() { return pick_on_host(0); }

__host__ int pick_template(int) = delete;
template <class T> __device__ int pick_template(T);
__device__ int call_device_template() { return pick_template(0); }

__host__ int pick_reference(int) = delete;
__device__ int pick_reference(const int &);
__host__ int pick_default(int) = delete;
__device__ int pick_default(int, int = 0);
__device__ int call_device_ties(int x) {
  return pick_reference(x) + pick_default(x);
}

// During device compilation both of these host-only candidates are on the
// wrong side. Select the live exact match and defer the target diagnostic.
__host__ void wrong_side(int);
__host__ void wrong_side(double) = delete;
inline __host__ __device__ void unused() { wrong_side(0); }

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

// A host attribute added after a bare deletion is ignored. A dual-target
// declaration of the same signature conflicts with the host deletion.
int host_added(int) = delete; // expected-note {{previous definition is here}}
__host__ int host_added(int);  // expected-warning {{attribute declaration must precede definition}}
int dual_conflict(int) = delete; // expected-note {{previous declaration is here}}
__host__ __device__ int dual_conflict(int); // expected-error {{__host__ __device__ function 'dual_conflict' cannot overload __host__ function 'dual_conflict'}}

// The trailing declaration still names the explicit host deletion.
__host__ int redeclared(int) = delete;
int redeclared(int); // expected-note {{candidate function has been explicitly deleted}}
__device__ long redeclared(long); // expected-note {{candidate function not viable}}
__device__ void use_redeclared() {
  static_assert(__is_same(decltype(redeclared(0)), long));
}
void use_redeclared_on_host() {
  redeclared(0); // expected-error {{call to deleted function 'redeclared'}}
}

extern "C" int c_pair(int) = delete;
extern "C" __device__ long c_pair(int);
__device__ void use_c_pair() {
  static_assert(__is_same(decltype(c_pair(0)), long));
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

// A dual-target declaration in the derived class also hides a matching
// bare deleted base member, in either declaration order.
struct BareBase {
  void f(int) = delete;
};
struct ConstexprDerived : BareBase {
  using BareBase::f;
  constexpr int f(int) { return 1; }
};
struct DualDerived : BareBase {
  __host__ __device__ int f(int);
  using BareBase::f;
};
__host__ __device__ int use_reverse_hiding(ConstexprDerived &c,
                                           DualDerived &d) {
  return c.f(0) + d.f(0);
}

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

// A bare deletion remains a candidate from either side of a dual-target
// caller, including when wrong-side overloads are excluded early.
__host__ int both(long);
__device__ int both(long);
int both(long long) = delete;
template <class T> __host__ __device__ constexpr bool can_call_both(T x) {
  return requires { both(x); };
}
__host__ __device__ void dual_check() {
  static_assert(can_call_both(0L));
  static_assert(!can_call_both(0));
  static_assert(!can_call_both(0LL));
}

namespace reopened {
__device__ int f(int);
}
namespace reopened {
void f(int) = delete;
}
__device__ int call_reopened() { return reopened::f(0); }

template <class T> __device__ int paired(T);
template <class T> int paired(T) = delete;
__device__ int call_paired() { return paired(0); }

// The instantiated functions have the same parameter types, but these are
// different templates rather than a host/device pair.
template <class T> __device__ int distinct(T);
template <class T, class U = int> int distinct(T) = delete;
template <class T> __device__ constexpr bool can_call_distinct(T x) {
  return requires { distinct(x); };
}
__device__ void check_distinct() { static_assert(!can_call_distinct(0)); }

struct RefQualified {
  __device__ void f(int) &; // expected-note {{candidate function}}
};
struct DeleteUnqualified : RefQualified {
  using RefQualified::f;
  void f(int) = delete; // expected-note {{candidate function has been explicitly deleted}}
};
struct DeletedHost {
  __host__ void f(int) = delete;
};
struct DeletedBare {
  void f(int) = delete;
};
struct WithHost : RefQualified, DeletedHost {
  using RefQualified::f;
  using DeletedHost::f;
};
struct WithBare : RefQualified, DeletedBare {
  using RefQualified::f;
  using DeletedBare::f;
};
template <class T> __device__ constexpr bool can_call_member() {
  return requires(T &x) { x.f(0); };
}
__device__ void check_ref_qualifiers(DeleteUnqualified &x) {
  x.f(0); // expected-error {{call to member function 'f' is ambiguous}}
  static_assert(can_call_member<WithHost>());
  static_assert(!can_call_member<WithBare>());
}

// Importing functions from unrelated namespaces or sibling bases does not
// make them host and device variants of the same declaration.
namespace ImportedBare {
int f(int) = delete;
}
namespace ImportedDevice {
__device__ int f(int);
}
namespace ImportedTogether {
using ImportedBare::f;
using ImportedDevice::f;
template <class T> __device__ constexpr bool can_call(T x) {
  return requires { f(x); };
}
}
namespace DirectAndImported {
using ImportedDevice::f;
int f(int) = delete;
template <class T> __device__ constexpr bool can_call(T x) {
  return requires { f(x); };
}
}

struct UnqualifiedDevice {
  __device__ int f(int);
};
struct UnqualifiedSiblings : UnqualifiedDevice, DeletedBare {
  using UnqualifiedDevice::f;
  using DeletedBare::f;
};

// Another using-declaration must preserve both the target pair in DeleteHost
// and the ambiguity between unrelated sibling members.
struct ReimportPair : DeleteHost {
  using DeleteHost::f;
};
struct ReimportSiblings : UnqualifiedSiblings {
  using UnqualifiedSiblings::f;
};

struct StaticAndInstance {
  static __device__ int f(int);
  int f(int) const = delete;
};

struct DeviceWiden {
  __device__ int f(long);
};
struct DeleteExact : DeviceWiden {
  using DeviceWiden::f;
  int f(int) = delete;
};

__device__ void check_lookup_context() {
  static_assert(!ImportedTogether::can_call(0));
  static_assert(!DirectAndImported::can_call(0));
  static_assert(!can_call_member<UnqualifiedSiblings>());
  static_assert(!can_call_member<StaticAndInstance>());
  static_assert(!can_call_member<DeleteExact>());
  static_assert(can_call_member<ReimportPair>());
  static_assert(!can_call_member<ReimportSiblings>());
}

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

struct HostUnsizedDeleted {
  __host__ void operator delete(void *) = delete;
  __device__ void operator delete(void *, size_t);
};
__device__ void destroy(HostUnsizedDeleted *p) { delete p; }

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

struct DualOverridesBare : BareVirtualBase {
  __host__ __device__ void f() override = delete;
};

struct DualVirtualBase {
  __host__ __device__ virtual void f() = delete;
};
struct BareVirtualOverride : DualVirtualBase {
  void f() override = delete;
};
struct DualVirtual : DualVirtualBase {
  __host__ __device__ void f() override = delete;
};
struct LiveDualVirtual {
  __host__ __device__ virtual void f() {} // expected-note {{overridden virtual function is here}}
};
struct DeleteVirtual : LiveDualVirtual {
  using LiveDualVirtual::f;
  void f() = delete; // expected-error {{deleted function 'f' cannot override a non-deleted function}}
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
