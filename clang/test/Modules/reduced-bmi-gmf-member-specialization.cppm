// Test that a reduced BMI keeps an implicit instantiation of a global module
// fragment template that has an explicitly specialized member, which
// instantiating it again in an importer would not reproduce.
//
// RUN: rm -rf %t
// RUN: mkdir -p %t
// RUN: split-file %s %t
//
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu -emit-reduced-module-interface %t/m.cppm -o %t/m.pcm
// RUN: %clang_cc1 -std=c++20 -triple x86_64-linux-gnu -fprebuilt-module-path=%t %t/use.cpp -emit-llvm -o - | FileCheck %s

//--- call_stop.h
template <bool StopExists>
struct call_stop {
  template <typename Service>
  static int call(Service &instance);
};

template <>
template <typename Service>
int call_stop<true>::call(Service &instance) {
  return instance.stop();
}

template <typename Service>
constexpr bool has_stop = requires(Service &s) { s.stop(); };

// call_stop<true> is only named through a dependent argument, so nothing in
// the BMI refers to it except its member specialization.
template <typename Service>
int stop_instance(Service &instance) {
  return call_stop<has_stop<Service>>::call(instance);
}

//--- m.cppm
module;
#include "call_stop.h"
export module m;
export using ::stop_instance;

//--- use.cpp
import m;
struct service {
  int stop() { return 42; }
};
int f(service &s) { return stop_instance(s); }

// CHECK: define {{.*}} @_ZN9call_stopILb1EE4callI7serviceEEiRT_(
