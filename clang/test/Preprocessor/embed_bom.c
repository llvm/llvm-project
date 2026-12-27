// RUN: rm -rf %t && mkdir -p %t
// RUN: printf '\x00\x00\xfe\xff\x01\x02' > %t/utf32be.bin
// RUN: %clang_cc1 -x c -std=c23 -fsyntax-only --embed-dir=%t -verify %s
// RUN: %clang_cc1 -x c -std=c23 -fsyntax-only -DCHECK_INCLUDE --embed-dir=%t -I%t -verify=inc %s

const unsigned char data[] = {
#embed "utf32be.bin"
};
_Static_assert(sizeof(data) == 6, "");
_Static_assert(data[0] == 0x00, "");
_Static_assert(data[1] == 0x00, "");
_Static_assert(data[2] == 0xfe, "");
_Static_assert(data[3] == 0xff, "");
_Static_assert(data[4] == 0x01, "");
_Static_assert(data[5] == 0x02, "");

// expected-no-diagnostics
#ifdef CHECK_INCLUDE
// Embedding a file first must not bypass BOM validation for #include.
#include "utf32be.bin" // inc-error {{UTF-32 (BE) byte order mark detected in}}
#endif
