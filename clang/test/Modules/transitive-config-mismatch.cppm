// Regression test for issue #254399.

// RUN: rm -rf %t
// RUN: split-file %s %t

// Build the consumer against the provider with exceptions disabled.
// RUN: %clang_cc1 -std=c++20 -emit-module-interface %t/provider.cppm \
// RUN:   -o %t/provider.pcm
// RUN: %clang_cc1 -std=c++20 -fexceptions -fcxx-exceptions \
// RUN:   -emit-module-interface %t/provider.cppm -o %t/provider-exceptions.pcm
// RUN: %clang_cc1 -std=c++20 -fmodule-file=provider=%t/provider.pcm \
// RUN:   -emit-module-interface %t/consumer.cppm -o %t/consumer.pcm

// A consistent set of BMI files is accepted.
// RUN: %clang_cc1 -std=c++20 -fmodule-file=consumer=%t/consumer.pcm \
// RUN:   -fmodule-file=provider=%t/provider.pcm -fsyntax-only %t/main.cpp

// Override the transitive provider with the exceptions-enabled BMI.
// RUN: not %clang_cc1 -std=c++20 -fmodule-file=consumer=%t/consumer.pcm \
// RUN:   -fmodule-file=provider=%t/provider-exceptions.pcm \
// RUN:   -fsyntax-only %t/main.cpp 2>&1 | FileCheck %s

// CHECK: error: exception handling was enabled in precompiled file '{{.*}}provider-exceptions.pcm' but is currently disabled
// CHECK: error: precompiled file '{{.*}}consumer.pcm' cannot be loaded due to a configuration mismatch with the current compilation

//--- provider.cppm
export module provider;

export template <typename T> struct Wrap {
  T value;
};
export using IntWrap = Wrap<int>;

//--- consumer.cppm
export module consumer;
import provider;

export IntWrap ConsumerValue();

//--- main.cpp
import consumer;
