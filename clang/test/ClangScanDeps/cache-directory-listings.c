// A scan does not list directories itself: its file system remembers what was
// not found for every translation unit. The command that it reports for the
// compile keeps the option.

// RUN: rm -rf %t && split-file %s %t
// RUN: sed -e "s|DIR|%/t|g" %t/cdb.json.in > %t/cdb.json
// RUN: clang-scan-deps -compilation-database %t/cdb.json \
// RUN:   -format experimental-full > %t/result.json
// RUN: FileCheck %s < %t/result.json

// CHECK: "command-line": [
// CHECK: "-fcache-directory-listings"
// CHECK: "file-deps": [
// CHECK: a.h

//--- cdb.json.in
[{
  "directory": "DIR",
  "command": "clang -c DIR/tu.c -o DIR/tu.o -IDIR/inc -fcache-directory-listings",
  "file": "DIR/tu.c"
}]
//--- inc/a.h
//--- tu.c
#include "a.h"
#if __has_include("missing.h")
#error found a file that does not exist
#endif
