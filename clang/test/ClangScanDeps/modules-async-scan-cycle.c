// Check that cycles in the module import graph get diagnosed with
// -async-scan-modules the same way they do without it. The asynchronous
// compiles of the modules on the cycle used to wait for each other until the
// implicit module lock timed out.
//
// The lock timeout is raised way past the timeout of the test itself, so that
// waiting for it gets noticed.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: sed -e "s|DIR|%/t|g" %t/cdb.json.in > %t/cdb.json

// RUN: not clang-scan-deps -compilation-database %t/cdb.json -j 1 \
// RUN:   -format experimental-full -async-scan-modules 2>&1 | FileCheck %s
// RUN: rm -rf %t/module-cache
// RUN: not clang-scan-deps -compilation-database %t/cdb.json -j 2 \
// RUN:   -format experimental-full -async-scan-modules 2>&1 | FileCheck %s

// CHECK: fatal error: cyclic dependency in module 'A': A -> B -> C -> A

//--- cdb.json.in
[{
  "directory": "DIR",
  "command": "clang -c DIR/tu1.c -IDIR -fmodules -fmodules-cache-path=DIR/module-cache -fimplicit-modules -fimplicit-module-maps -Xclang -fimplicit-modules-lock-timeout=3600",
  "file": "DIR/tu1.c"
},
{
  "directory": "DIR",
  "command": "clang -c DIR/tu2.c -IDIR -fmodules -fmodules-cache-path=DIR/module-cache -fimplicit-modules -fimplicit-module-maps -Xclang -fimplicit-modules-lock-timeout=3600",
  "file": "DIR/tu2.c"
}]

//--- module.modulemap
module A { header "a.h" }
module B { header "b.h" }
module C { header "c.h" }

//--- a.h
#pragma once
#include "b.h"
//--- b.h
#pragma once
#include "c.h"
//--- c.h
#pragma once
#include "a.h"

//--- tu1.c
#include "a.h"
//--- tu2.c
#include "a.h"
