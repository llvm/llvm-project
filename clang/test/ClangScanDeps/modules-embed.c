// Check that the #embed directives and __has_embed checks in a
// module are reported as file dependencies of the module, both when the module
// is first built during the scan and when it is loaded from an existing PCM,
// and that the explicitly-built module embeds the right contents.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: sed -e "s|DIR|%/t|g" %t/cdb.json.in > %t/cdb.json

// Scan with an empty module cache
// RUN: clang-scan-deps -compilation-database %t/cdb.json -format experimental-full -module-files-dir %t/build > %t/deps1.json
// RUN: sed 's:\\\\\?:/:g' %t/deps1.json | FileCheck %s -DPREFIX=%/t

// Scan again, populated cache
// RUN: clang-scan-deps -compilation-database %t/cdb.json -format experimental-full -module-files-dir %t/build > %t/deps2.json
// RUN: sed 's:\\\\\?:/:g' %t/deps2.json | FileCheck %s -DPREFIX=%/t

// CHECK:      "modules": [
// CHECK-NEXT:   {
// CHECK:          "file-deps": [
// CHECK-NEXT:       "[[PREFIX]]/include/module.modulemap",
// CHECK-NEXT:       "[[PREFIX]]/include/M.h",
// CHECK-NEXT:       "[[PREFIX]]/include/quoted.bin",
// CHECK-NEXT:       "[[PREFIX]]/embed-dir/angled.bin",
// CHECK-NEXT:       "[[PREFIX]]/include/has_embed.bin"
// CHECK-NEXT:     ],
// CHECK:          "name": "M"
// CHECK-NEXT:   }
// CHECK-NEXT: ],
// CHECK:      "translation-units": [
// CHECK:            "file-deps": [
// CHECK-NEXT:         "[[PREFIX]]/tu.c"
// CHECK-NEXT:       ],

// Build explicitly and check the embedded contents in IR.
// RUN: %deps-to-rsp %t/deps1.json --module-name=M > %t/M.rsp
// RUN: %deps-to-rsp %t/deps1.json --tu-index=0 > %t/tu.rsp
// RUN: %clang @%t/M.rsp
// RUN: %clang @%t/tu.rsp
// RUN: FileCheck %s --input-file=%t/tu.ll --check-prefixes=IR,IR1

// Modify an embedded file and check that the scan picks up the change and the
// explicit build embeds the new contents.
// RUN: cp %t/quoted2.bin %t/include/quoted.bin
// RUN: clang-scan-deps -compilation-database %t/cdb.json -format experimental-full -module-files-dir %t/build > %t/deps3.json
// RUN: sed 's:\\\\\?:/:g' %t/deps3.json | FileCheck %s -DPREFIX=%/t
// RUN: %deps-to-rsp %t/deps3.json --module-name=M > %t/M.rsp
// RUN: %deps-to-rsp %t/deps3.json --tu-index=0 > %t/tu.rsp
// RUN: %clang @%t/M.rsp
// RUN: %clang @%t/tu.rsp
// RUN: FileCheck %s --input-file=%t/tu.ll --check-prefixes=IR,IR2

// IR1-DAG: @quoted = internal constant [{{[0-9]+}} x i8] c"initial quoted
// IR2-DAG: @quoted = internal constant [{{[0-9]+}} x i8] c"changed quoted contents
// IR-DAG:  @angled = internal constant [{{[0-9]+}} x i8] c"angled
// IR-DAG:  @has_embed_found = internal constant i32 1

//--- cdb.json.in
[{
  "directory": "DIR",
  "command": "clang -std=c23 -S -emit-llvm DIR/tu.c -o DIR/tu.ll -fmodules -fimplicit-module-maps -fmodules-cache-path=DIR/cache -I DIR/include --embed-dir=DIR/embed-dir",
  "file": "DIR/tu.c"
}]

//--- include/module.modulemap
module M { header "M.h" }

//--- include/M.h
static const char quoted[] = {
#embed "quoted.bin"
};

static const char angled[] = {
#embed <angled.bin>
};

#if __has_embed("has_embed.bin") == __STDC_EMBED_FOUND__
static const int has_embed_found = 1;
#else
static const int has_embed_found = 0;
#endif

#if 0
#embed "skipped.bin"
#endif

//--- include/quoted.bin
initial quoted
//--- embed-dir/angled.bin
angled
//--- include/has_embed.bin
has_embed
//--- include/skipped.bin
skipped
//--- quoted2.bin
changed quoted contents

//--- tu.c
#include "M.h"

const char *get_quoted(void) { return quoted; }
const char *get_angled(void) { return angled; }
const int *get_has_embed_found(void) { return &has_embed_found; }
