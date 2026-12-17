//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Test stepping into and returning from a callee that shares its caller's CFA.
///
//===----------------------------------------------------------------------===//

// REQUIRES: native, target-x86_64, system-linux
// RUN: %clang_host -g -O0 %s -o %t
// RUN: %lldb -b -o "breakpoint set -p 'callq +callee'" -o run \
// RUN:   -o step -o step %t | FileCheck %s

// CHECK: stop reason = breakpoint
// CHECK: {{^\* thread .*}}stop reason = step in
__attribute__((noinline)) int callee(int arg) {
  // CHECK-NEXT: frame #0: {{.*}}`callee(arg=1) at same-cfa.c:[[#@LINE+1]]
  return arg + 1;
}

// Move the return address off the stack so that caller and callee have
// the same CFA. This leaf callee leaves the scratch register r11 alone.
__attribute__((naked)) int caller(int arg) {
  __asm__("popq %r11\n"
          ".cfi_def_cfa_offset 0\n"
          ".cfi_register %rip, %r11");
  __asm__("callq callee");
  // CHECK: {{^\* thread .*}}stop reason = step in
  // CHECK-NEXT: frame #0: {{.*}}`caller{{.*}} at same-cfa.c:[[#@LINE+1]]
  __asm__("pushq %r11\n"
          ".cfi_def_cfa_offset 8\n"
          ".cfi_restore %rip\n"
          "retq");
}

int main(void) { return caller(1); }
