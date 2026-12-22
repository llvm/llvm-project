// Check that a PCM validated by the scanner is not validated again in the same
// build session, even when the validation happens within the same second the
// scanning service (and therefore its build session) was created.

// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: sed -e "s|DIR|%/t|g" %t/cdb.json.template > %t/cdb.json

// Note: The driver requires -fbuild-session-timestamp= alongside
// -fmodules-validate-once-per-build-session, but its value is just a
// placeholder. The scanner replaces it with the build session timestamp of the
// scanning service, which is created right before the scan starts.

// The PCM built by tu1.c is considered validated in this build session, so
// neither the reload in tu1.c nor the load in tu2.c validates its input files
// again.
// RUN: clang-scan-deps -compilation-database %t/cdb.json \
// RUN:   -format experimental-full -j 1 -o %t/deps.json 2>&1 \
// RUN:   | FileCheck %s --allow-empty
// CHECK-NOT: remark: validating

//--- cdb.json.template
[{
  "directory": "DIR",
  "command": "clang -fsyntax-only DIR/tu1.c -fmodules -fimplicit-module-maps -fmodules-cache-path=DIR/cache -fbuild-session-timestamp=1 -fmodules-validate-once-per-build-session -Rmodule-validation",
  "file": "DIR/tu1.c"
}, {
  "directory": "DIR",
  "command": "clang -fsyntax-only DIR/tu2.c -fmodules -fimplicit-module-maps -fmodules-cache-path=DIR/cache -fbuild-session-timestamp=1 -fmodules-validate-once-per-build-session -Rmodule-validation",
  "file": "DIR/tu2.c"
}]

//--- module.modulemap
module M { header "M.h" }

//--- M.h
void m(void);

//--- tu1.c
#include "M.h"

//--- tu2.c
#include "M.h"
