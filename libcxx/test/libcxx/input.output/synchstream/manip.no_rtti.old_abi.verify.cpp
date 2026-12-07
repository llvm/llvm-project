//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: std-at-least-c++20
// UNSUPPORTED: no-localization
// UNSUPPORTED: libcpp-has-no-experimental-syncstream
// UNSUPPORTED: libcpp-abi-syncbuf-manip-virtual

// ADDITIONAL_COMPILE_FLAGS: -fno-rtti

// Without RTTI, the manipulators are not provided.

#include <ostream>
#include <syncstream>

void test(std::ostream& os, std::osyncstream& ss) {
  os << std::emit_on_flush;   // expected-error {{no member named 'emit_on_flush' in namespace 'std'}}
  os << std::noemit_on_flush; // expected-error {{no member named 'noemit_on_flush' in namespace 'std'}}
  os << std::flush_emit;      // expected-error {{no member named 'flush_emit' in namespace 'std'}}
  ss << std::emit_on_flush;   // expected-error {{no member named 'emit_on_flush' in namespace 'std'}}
  ss << std::noemit_on_flush; // expected-error {{no member named 'noemit_on_flush' in namespace 'std'}}
  ss << std::flush_emit;      // expected-error {{no member named 'flush_emit' in namespace 'std'}}
}
