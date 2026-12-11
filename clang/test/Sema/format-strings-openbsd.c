// RUN: %clang_cc1 -fsyntax-only -verify -triple x86_64-unknown-openbsd %s
// RUN: %clang_cc1 -fsyntax-only -verify -triple sparc64-unknown-openbsd %s

// Test OpenBSD kernel printf extensions.
int openbsd_kernel_printf(const char *, ...) __attribute__((__format__(__kprintf__, 1, 2)));

void check_openbsd_kernel_extensions(int i, long l, long long ll, short h,
                                     __SIZE_TYPE__ z) {
  // %b expects an unsigned int, or the type given by the length modifier,
  // and a char *
  openbsd_kernel_printf("reg=%b\n", i, "\10\2BITTWO\1BITONE\n"); // no-warning
  openbsd_kernel_printf("reg=%b\n", l, "\10\2BITTWO\1BITONE\n"); // expected-warning{{format specifies type 'unsigned int' but the argument has type 'long'}}
  openbsd_kernel_printf("reg=%hb\n", h, "\10\2BITTWO\1BITONE\n"); // no-warning
  openbsd_kernel_printf("reg=%lb\n", l, "\10\2BITTWO\1BITONE\n"); // no-warning
  openbsd_kernel_printf("reg=%lb\n", i, "\10\2BITTWO\1BITONE\n"); // expected-warning{{format specifies type 'unsigned long' but the argument has type 'int'}}
  openbsd_kernel_printf("reg=%llb\n", ll, "\10\2BITTWO\1BITONE\n"); // no-warning
  openbsd_kernel_printf("reg=%llb\n", i, "\10\2BITTWO\1BITONE\n"); // expected-warning{{format specifies type 'unsigned long long' but the argument has type 'int'}}
  openbsd_kernel_printf("reg=%qb\n", ll, "\10\2BITTWO\1BITONE\n"); // no-warning
  openbsd_kernel_printf("reg=%zb\n", z, "\10\2BITTWO\1BITONE\n"); // no-warning
  openbsd_kernel_printf("reg=%Lb\n", ll, "\10\2BITTWO\1BITONE\n"); // expected-warning{{length modifier 'L' results in undefined behavior or no effect with 'b' conversion specifier}} expected-note{{did you mean to use 'll'?}}
  openbsd_kernel_printf("reg=%llb\n", ll, l); // expected-warning{{format specifies type 'char *' but the argument has type 'long'}}
  openbsd_kernel_printf("reg=%llb\n", ll); // expected-warning{{more '%' conversions than data arguments}}
  openbsd_kernel_printf("reg=%llb\n", ll, "\10\2BITTWO\1BITONE\n", l); // expected-warning{{data argument not used by format string}}
}
