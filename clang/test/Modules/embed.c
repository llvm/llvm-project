// Check that #embed directives from modules work and that modules using #embed
// and __has_embed are rebuilt correctly.

// RUN: rm -rf %t
// RUN: split-file %s %t

// DEFINE: %{compile} = %clang_cc1 -std=c23 -fmodules -fimplicit-module-maps \
// DEFINE:   -fdisable-module-hash -fmodules-cache-path=%t/cache \
// DEFINE:   -I %t/include --embed-dir=%t/embed-dir -emit-llvm -o - %t/tu.c

// RUN: %{compile} | FileCheck %s --check-prefixes=QUOTED1,ANGLED1,EMPTY
// RUN: %clang_cc1 -module-file-info %t/cache/M.pcm | FileCheck %s --check-prefix=INPUTS

// INPUTS-DAG: Input file: {{.*}}include{{/|\\}}quoted.bin
// INPUTS-DAG: Input file: {{.*}}embed-dir{{/|\\}}angled.bin
// INPUTS-DAG: Input file: {{.*}}include{{/|\\}}maybe_empty.bin

// RUN: cp %t/quoted2.bin %t/include/quoted.bin
// RUN: %{compile} | FileCheck %s --check-prefixes=QUOTED2,ANGLED1,EMPTY

// RUN: cp %t/angled2.bin %t/embed-dir/angled.bin
// RUN: %{compile} | FileCheck %s --check-prefixes=QUOTED2,ANGLED2,EMPTY

// Only the size of a __has_embed file matters, so an mtime change alone should
// not cause a rebuild.
// RUN: touch -m -a -t 202901010000 %t/include/maybe_empty.bin
// RUN: %{compile} -Rmodule-build 2> %t/remarks.txt | FileCheck %s --check-prefixes=QUOTED2,ANGLED2,EMPTY
// RUN: FileCheck %s --check-prefix=NO_REBUILD --allow-empty < %t/remarks.txt
// NO_REBUILD-NOT: remark: building module

// RUN: cp %t/nonempty.bin %t/include/maybe_empty.bin
// RUN: %{compile} -Rmodule-build 2> %t/remarks.txt | FileCheck %s --check-prefixes=QUOTED2,ANGLED2,NONEMPTY
// RUN: FileCheck %s --check-prefix=REBUILD < %t/remarks.txt
// REBUILD: remark: building module 'M'

// A file that is both #embed'd and __has_embed'd must be validated by its
// contents, not just its size, even when __has_embed comes after #embed. Change
// only the contents and mtime, not the size.
// RUN: cp %t/quoted3.bin %t/include/quoted.bin
// RUN: touch -m -a -t 202902010000 %t/include/quoted.bin
// RUN: %{compile} -Rmodule-build 2> %t/remarks.txt | FileCheck %s --check-prefixes=QUOTED3,ANGLED2,NONEMPTY
// RUN: FileCheck %s --check-prefix=REBUILD < %t/remarks.txt

// QUOTED1-DAG: @quoted = internal constant [{{[0-9]+}} x i8] c"initial quoted
// QUOTED2-DAG: @quoted = internal constant [{{[0-9]+}} x i8] c"changed quoted contents
// QUOTED3-DAG: @quoted = internal constant [{{[0-9]+}} x i8] c"changed quoted CONTENTS
// ANGLED1-DAG: @angled = internal constant [{{[0-9]+}} x i8] c"initial angled
// ANGLED2-DAG: @angled = internal constant [{{[0-9]+}} x i8] c"changed angled contents
// EMPTY-DAG: @maybe_empty_is_empty = internal constant i32 1
// NONEMPTY-DAG: @maybe_empty_is_empty = internal constant i32 0

//--- include/module.modulemap
module M { header "M.h" }

//--- include/M.h
static const char quoted[] = {
#embed "quoted.bin"
};
#if !__has_embed("quoted.bin")
#error quoted.bin should be found
#endif

static const char angled[] = {
#embed <angled.bin>
};

#if __has_embed("maybe_empty.bin") == __STDC_EMBED_EMPTY__
static const int maybe_empty_is_empty = 1;
#else
static const int maybe_empty_is_empty = 0;
#endif

//--- include/quoted.bin
initial quoted
//--- embed-dir/angled.bin
initial angled
//--- include/maybe_empty.bin
//--- quoted2.bin
changed quoted contents
//--- quoted3.bin
changed quoted CONTENTS
//--- angled2.bin
changed angled contents
//--- nonempty.bin
nonempty

//--- tu.c
#include "M.h"

const char *get_quoted(void) { return quoted; }
const char *get_angled(void) { return angled; }
const int *get_maybe_empty_is_empty(void) { return &maybe_empty_is_empty; }
