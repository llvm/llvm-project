// Check that the resources of #embed directives and __has_embed checks are
// reported as dependencies.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: sed -e "s|DIR|%/t|g" %t/cdb.json.in > %t/cdb.json
// RUN: clang-scan-deps -compilation-database %t/cdb.json -format experimental-full -mode preprocess > %t/deps1.json
// RUN: sed 's:\\\\\?:/:g' %t/deps1.json | FileCheck %s -DPREFIX=%/t
// RUN: clang-scan-deps -compilation-database %t/cdb.json -format experimental-full -mode preprocess-dependency-directives > %t/deps2.json
// RUN: sed 's:\\\\\?:/:g' %t/deps2.json | FileCheck %s -DPREFIX=%/t

// CHECK:      "file-deps": [
// CHECK-NOT: skipped.bin
// CHECK-NOT: missing.bin
// CHECK:        "[[PREFIX]]/tu.c",
// CHECK-NEXT:   "[[PREFIX]]/quoted.bin",
// CHECK-NEXT:   "[[PREFIX]]/sub/header.h",
// CHECK-NEXT:   "[[PREFIX]]/sub/nested.bin",
// CHECK-NEXT:   "[[PREFIX]]/embed-dir/angled.bin",
// CHECK-NEXT:   "[[PREFIX]]/params.bin",
// CHECK-NEXT:   "[[PREFIX]]/has_embed.bin"
// CHECK-NEXT: ],

//--- cdb.json.in
[{
  "directory": "DIR",
  "command": "clang -std=c23 -c DIR/tu.c -o DIR/tu.o --embed-dir=DIR/embed-dir",
  "file": "DIR/tu.c"
}]

//--- tu.c
const char quoted[] = {
#embed "quoted.bin"
};

#include "sub/header.h"

const char angled[] = {
#embed <angled.bin>
};

const char params[] = {
#embed "params.bin" limit(1) prefix(0,) suffix(,0) if_empty(0)
};

#if __has_embed("has_embed.bin")
#endif

#if __has_embed("missing.bin")
#endif

#if 0
#embed "skipped.bin"
#endif

//--- quoted.bin
abc
//--- sub/header.h
const char nested[] = {
#embed "nested.bin"
};
//--- sub/nested.bin
nested
//--- embed-dir/angled.bin
angled
//--- params.bin
params
//--- has_embed.bin
has_embed
//--- skipped.bin
skipped
