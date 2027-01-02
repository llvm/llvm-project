//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// REQUIRES: target={{(aarch64|x86_64)-.+}}
// UNSUPPORTED: target={{.*-windows.*}}, target={{.*-apple.*}}
// UNSUPPORTED: msan
// ADDITIONAL_COMPILE_FLAGS(tsan): -fno-exceptions

#undef NDEBUG
#include <assert.h>
#include <libunwind.h>

template <bool Signal> __attribute__((noinline)) void check() {
  if (Signal)
    asm volatile(".cfi_signal_frame");

  unw_context_t context;
  unw_cursor_t cursor;
  assert(unw_getcontext(&context) == 0);
  assert(unw_init_local(&cursor, &context) == 0);
  assert(unw_step(&cursor) > 0);

  // Both the argument size and the rule for register 0 change at this IP.
  unw_proc_info_t info;
  assert(unw_get_proc_info(&cursor, &info) == 0);
  assert(info.gp == (Signal ? 16 : 0));

  assert(unw_set_reg(&cursor, 0, 1) == 0);
  assert(unw_set_reg(&cursor, 1, 2) == 0);
  assert(unw_step(&cursor) > 0);
  unw_word_t value;
  assert(unw_get_reg(&cursor, 0, &value) == 0);
  assert(value == (Signal ? 2 : 1));
}

// Stack protector checks can move the CFI row past the return address.
__attribute__((noinline, no_stack_protector)) void caller(void (*callee)()) {
  callee();
  asm volatile(".cfi_escape 0x2e, 16\n" // DW_CFA_GNU_args_size
               ".cfi_register 0, 1\n"
               "nop\n"
               ".cfi_escape 0x2e, 0");
}

int main(int, char **) {
  caller(check<false>);
  caller(check<true>);
  return 0;
}
