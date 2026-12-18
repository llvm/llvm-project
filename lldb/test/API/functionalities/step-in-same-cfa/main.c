//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

__attribute__((noinline)) int callee(int arg) {
  return arg + 1; // Stop here after the prologue.
}

// Move the return address off the stack so that caller and callee have
// the same CFA. This leaf callee leaves the scratch register r11 alone.
__attribute__((naked)) int caller(int arg) {
  __asm__("popq %r11\n"
          ".cfi_def_cfa_offset 0\n"
          ".cfi_register %rip, %r11");
  __asm__("callq callee");
  __asm__("pushq %r11\n"
          ".cfi_def_cfa_offset 8\n"
          ".cfi_restore %rip\n"
          "retq");
}

int main(void) { return caller(1); }
