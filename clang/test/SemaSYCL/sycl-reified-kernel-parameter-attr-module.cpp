// Test that the sycl_reified_kernel_parameter attribute is appropriately
// handled across module boundaries.

// This test exercises ODR violations involving classes inconsistently
// declared with the sycl_reified_kernel_parameter attribute across modules.
// The resulting behavior depends on the order in which modules are imported.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -fmodules-cache-path=%t \
// RUN:   -std=c++17 -fsycl-is-host %t/test1.cpp -verify
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -fmodules-cache-path=%t \
// RUN:   -std=c++17 -fsycl-is-device %t/test1.cpp -verify
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -fmodules-cache-path=%t \
// RUN:   -std=c++17 -fsycl-is-host %t/test2.cpp -verify
// RUN: %clang_cc1 -fmodules -fimplicit-module-maps -fmodules-cache-path=%t \
// RUN:   -std=c++17 -fsycl-is-device %t/test2.cpp -verify

#--- module.modulemap
module M1 { header "m1.h" }
module M2 { header "m2.h" }


#--- common.h
struct [[clang::sycl_reified_kernel_parameter]] SRKP {};


#--- m1.h
#include "common.h"

struct [[clang::sycl_reified_kernel_parameter]] SRKP1 {};
struct SRKP2 {};


#--- m2.h
#include "common.h"

struct SRKP1 {};
struct [[clang::sycl_reified_kernel_parameter]] SRKP2 {};


#--- test.h
namespace ns {
template<typename KI, typename... Ts>
auto sycl_kernel_launch(Ts&...) {
  return [](SRKP& srkp) {};
}
template<typename KI, typename... Ts>
auto sycl_reify_kernel_parameters(Ts&...) {
  return [](SRKP& srkp) {};
}
template<typename KN, typename KT>
[[clang::sycl_kernel_entry_point(KN)]]
void skep(KT k) {
  k();
}
void test(SRKP srkp) {
  skep<struct KN>([=] { (void)srkp; });
}
} // ns1 namespace

namespace ns1 {
template<typename KI, typename... Ts>
// expected {{candidate function}} for test1.cpp
auto sycl_kernel_launch(Ts&...) {
  return [](SRKP1& srkp) {};
}
template<typename KI, typename... Ts>
auto sycl_reify_kernel_parameters(Ts&...) {
  return [](SRKP1& srkp) {};
}
template<typename KN, typename KT>
// expected {{in implicit call to 'sycl_kernel_launch' with template argument}} for test1.cpp
// expected {{this indicates a problem with the SYCL runtime header files}} for test1.cpp
[[clang::sycl_kernel_entry_point(KN)]]
// expected {{no matching function for call to 'sycl_kernel_launch'}} for test1.cpp.
void skep(KT k) {
  k();
}
void test1(SRKP1 srkp) {
  // expected {{in instantiation of function template specialization 'ns1::skep<KN, (lambda at {{.*}})>' requested here}} for test1.cpp
  skep<struct KN>([=] { (void)srkp; });
}
} // ns1 namespace

namespace ns2 {
template<typename KI, typename... Ts>
// expected {{candidate function}} for test1.cpp
auto sycl_kernel_launch(Ts&...) {
  return [](SRKP2& srkp) {};
}
template<typename KI, typename... Ts>
auto sycl_reify_kernel_parameters(Ts&...) {
  return [](SRKP2& srkp) {};
}
template<typename KN, typename KT>
// expected {{in implicit call to 'sycl_kernel_launch' with template argument}} for test1.cpp
// expected {{this indicates a problem with the SYCL runtime header files}} for test1.cpp
[[clang::sycl_kernel_entry_point(KN)]]
// expected {{no matching function for call to 'sycl_kernel_launch'}} for test1.cpp.
void skep(KT k) {
  k();
}
void test2(SRKP2 srkp) {
  // expected {{in instantiation of function template specialization 'ns2::skep<KN, (lambda at {{.*}})>' requested here}} for test1.cpp
  skep<struct KN>([=] { (void)srkp; });
}
} // ns2 namespace


#--- test1.cpp
#include "m1.h"
#include "m2.h"
#include "test.h"

// expected-error@m1.h:3 {{'SRKP1' has different definitions in different modules; definition in module 'M1' is here}}
// expected-error@m1.h:4 {{'SRKP2' has different definitions in different modules; definition in module 'M1' is here}}
// expected-note@m2.h:3  {{definition in module 'M2' is here}}
// expected-note@m2.h:4  {{definition in module 'M2' is here}}

// expected-note-re@test.h:23  {{candidate function {{.*}} not viable: expects an lvalue for 1st argument}}
// expected-note@test.h:33     {{in implicit call to 'sycl_kernel_launch' with template argument}}
// expected-note@test.h:33     {{this indicates a problem with the SYCL runtime header files}}
// expected-error@test.h:35    {{no matching function for call to 'sycl_kernel_launch'}}
// expected-note-re@test.h:40  {{in instantiation of function template specialization 'ns1::skep<KN, (lambda at {{.*}})>' requested here}}


#--- test2.cpp
#include "m2.h"
#include "m1.h"
#include "test.h"

// expected-error@m2.h:3 {{'SRKP1' has different definitions in different modules; definition in module 'M2' is here}}
// expected-error@m2.h:4 {{'SRKP2' has different definitions in different modules; definition in module 'M2' is here}}
// expected-note@m1.h:3  {{definition in module 'M1' is here}}
// expected-note@m1.h:4  {{definition in module 'M1' is here}}

// expected-note-re@test.h:47  {{candidate function {{.*}} not viable: expects an lvalue for 1st argument}}
// expected-note@test.h:57     {{in implicit call to 'sycl_kernel_launch' with template argument}}
// expected-note@test.h:57     {{this indicates a problem with the SYCL runtime header files}}
// expected-error@test.h:59    {{no matching function for call to 'sycl_kernel_launch'}}
// expected-note-re@test.h:64  {{in instantiation of function template specialization 'ns2::skep<KN, (lambda at {{.*}})>' requested here}}
