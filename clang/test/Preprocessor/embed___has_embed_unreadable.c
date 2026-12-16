// Check that __has_embed only needs to stat the file, not read it.

// UNSUPPORTED: system-windows

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: chmod 000 %t/empty.bin %t/nonempty.bin

// RUN: %clang_cc1 -std=c23 -fsyntax-only %t/tu.c -verify

//--- empty.bin
//--- nonempty.bin
nonempty
//--- tu.c
#if __has_embed("nonempty.bin") != __STDC_EMBED_FOUND__
#error nonempty.bin should be found
#endif
#if __has_embed("nonempty.bin" limit(0)) != __STDC_EMBED_EMPTY__
#error nonempty.bin with limit(0) should be empty
#endif
#if __has_embed("empty.bin") != __STDC_EMBED_EMPTY__
#error empty.bin should be empty
#endif

// expected-no-diagnostics
