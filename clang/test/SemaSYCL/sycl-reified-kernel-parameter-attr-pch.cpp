// Test that the sycl_reified_kernel_parameter attribute is appropriately
// handled across PCH boundaries.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: %clang_cc1 -std=c++17 -fsycl-is-host -emit-pch -x c++-header \
// RUN:   %t/pch.h -o %t/pch.h.host.pch
// RUN: %clang_cc1 -std=c++17 -fsycl-is-host -verify \
// RUN:   -include-pch %t/pch.h.host.pch %t/test.cpp
// RUN: %clang_cc1 -std=c++17 -fsycl-is-device -emit-pch -x c++-header \
// RUN:   %t/pch.h -o %t/pch.h.device.pch
// RUN: %clang_cc1 -std=c++17 -fsycl-is-device -verify \
// RUN:   -include-pch %t/pch.h.device.pch %t/test.cpp

#--- pch.h
struct [[clang::sycl_reified_kernel_parameter]] SRKP {};

#--- test.cpp
// expected-no-diagnostics

template<typename KI, typename... Ts>
auto sycl_kernel_launch(Ts&...) {
  return [](SRKP&) {};
}

template<typename KI, typename... Ts>
auto sycl_reify_kernel_parameters(Ts&...) {
  return [](SRKP&) {};
}

template<typename KN, typename KT>
[[clang::sycl_kernel_entry_point(KN)]]
void skep(KT k) {
  k();
}

void f(SRKP srkp) {
  skep<struct KN>([=] { (void)srkp; });
}
