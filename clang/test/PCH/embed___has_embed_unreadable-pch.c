// Check that __has_embed only needs to stat the file, not read it when writing
// a PCH, which records the file as an input.

// UNSUPPORTED: system-windows

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: chmod 000 %t/empty.bin %t/nonempty.bin

// RUN: %clang_cc1 -std=c23 -emit-pch -x c-header %t/has_embed.h -o %t/normal.pch
// RUN: %clang_cc1 -std=c23 -fsyntax-only %t/tu.c -include-pch %t/normal.pch -verify

// RUN: %clang_cc1 -std=c23 -emit-pch -x c-header -I %t %t/has_embed.h -o %t/content.pch -fvalidate-ast-input-files-content
// RUN: %clang_cc1 -std=c23 -fsyntax-only -I %t %t/tu.c -include-pch %t/content.pch -verify -fvalidate-ast-input-files-content

//--- empty.bin
//--- nonempty.bin
nonempty
//--- has_embed.h
#if __has_embed("nonempty.bin") != __STDC_EMBED_FOUND__
#error nonempty.bin should be found
#endif
#if __has_embed("nonempty.bin" limit(0)) != __STDC_EMBED_EMPTY__
#error nonempty.bin with limit(0) should be empty
#endif
#if __has_embed("empty.bin") != __STDC_EMBED_EMPTY__
#error empty.bin should be empty
#endif

//--- tu.c
// expected-no-diagnostics
