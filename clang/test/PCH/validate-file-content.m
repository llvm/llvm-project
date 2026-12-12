// Check driver works
// RUN: %clang -x objective-c-header -fsyntax-only -fpch-validate-input-files-content %s -### 2>&1 | FileCheck --check-prefix=CHECK-CC1 %s
// CHECK-CC1: -fvalidate-ast-input-files-content
//
// PCH only: Test that a mtime mismatch without content change is fine
// RUN: rm -rf %t
// RUN: mkdir %t
// RUN: echo '// m.h' > %t/m.h
// RUN: echo '#include "m.h"' > %t/a.h
// RUN: %clang_cc1 -emit-pch -o %t/a.pch -I %t -x objective-c-header %t/a.h -fvalidate-ast-input-files-content
// RUN: touch -m -a -t 202901010000 %t/m.h
// RUN: %clang_cc1 -fsyntax-only -I %t -include-pch %t/a.pch %s -verify -fvalidate-ast-input-files-content
//
// PCH only: Test that a mtime mismatch with content change
// RUN: rm -rf %t
// RUN: mkdir %t
// RUN: echo '// m.h' > %t/m.h
// RUN: echo '#include "m.h"' > %t/a.h
// RUN: %clang_cc1 -emit-pch -o %t/a.pch -I %t -x objective-c-header %t/a.h -fvalidate-ast-input-files-content
// RUN: echo '// m.x' > %t/m.h
// RUN: touch -m -a -t 202901010000 %t/m.h
// RUN: not %clang_cc1 -fsyntax-only -I %t -include-pch %t/a.pch %s -fvalidate-ast-input-files-content 2> %t/stderr
// RUN: FileCheck %s < %t/stderr
//
// CHECK: file '[[M_H:.*[/\\]m\.h]]' has been modified since the precompiled header '[[A_PCH:.*[/\\]a\.pch]]' was built
// CHECK: note: content changed
// CHECK: earlier input file validation has covered only user files
//
// PCH only: Test that an mtime mismatch without content change is fine
// RUN: rm -rf %t
// RUN: mkdir %t
// RUN: echo 'embed' > %t/e.bin
// RUN: echo 'has_embed' > %t/h.bin
// RUN: echo 'const char e[] = {' > %t/a.h
// RUN: echo '#embed "e.bin"' >> %t/a.h
// RUN: echo '};' >> %t/a.h
// RUN: echo '#if __has_embed("h.bin")' >> %t/a.h
// RUN: echo '#endif' >> %t/a.h
// RUN: %clang_cc1 -emit-pch -o %t/a.pch -I %t -x objective-c-header %t/a.h -fvalidate-ast-input-files-content
// RUN: touch -m -a -t 202901010000 %t/e.bin %t/h.bin
// RUN: %clang_cc1 -fsyntax-only -I %t -include-pch %t/a.pch %s -verify -fvalidate-ast-input-files-content
//
// PCH only: Test that a content change of a __has_embed file is fine as long as
// the size is the same, since only the size affects the result
// RUN: echo 'has_embeX' > %t/h.bin
// RUN: touch -m -a -t 202901010000 %t/h.bin
// RUN: %clang_cc1 -fsyntax-only -I %t -include-pch %t/a.pch %s -verify -fvalidate-ast-input-files-content
//
// PCH only: Test a size change of a __has_embed file
// RUN: echo 'has_embed changed' > %t/h.bin
// RUN: not %clang_cc1 -fsyntax-only -I %t -include-pch %t/a.pch %s -fvalidate-ast-input-files-content 2> %t/stderr
// RUN: FileCheck %s --check-prefix=HAS_EMBED < %t/stderr
// RUN: echo 'has_embed' > %t/h.bin
//
// HAS_EMBED: file '{{.*[/\\]}}h.bin' has been modified since the precompiled header '{{.*[/\\]}}a.pch' was built
// HAS_EMBED: note: size changed
//
// PCH only: Test that a __has_embed file that has a content cache entry via
// -fmodules-embed-file is still validated by size only.
// RUN: %clang_cc1 -emit-pch -o %t/b.pch -I %t -x objective-c-header %t/a.h -fvalidate-ast-input-files-content -fmodules-embed-file=%t/h.bin
// RUN: echo 'has_embeX' > %t/h.bin
// RUN: touch -m -a -t 202901010000 %t/h.bin
// RUN: %clang_cc1 -fsyntax-only -I %t -include-pch %t/b.pch %s -verify -fvalidate-ast-input-files-content
// RUN: echo 'has_embed' > %t/h.bin
//
// PCH only: Test an mtime mismatch with content change of an #embed
// RUN: echo 'embeX' > %t/e.bin
// RUN: touch -m -a -t 202901010000 %t/e.bin
// RUN: not %clang_cc1 -fsyntax-only -I %t -include-pch %t/a.pch %s -fvalidate-ast-input-files-content 2> %t/stderr
// RUN: FileCheck %s --check-prefix=EMBED < %t/stderr
//
// EMBED: file '{{.*[/\\]}}e.bin' has been modified since the precompiled header '{{.*[/\\]}}a.pch' was built
// EMBED: note: content changed
// expected-no-diagnostics
