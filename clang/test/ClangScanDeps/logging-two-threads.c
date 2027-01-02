// Test that when two threads are scanning two different TUs, we log an expected
// number of events, and for each pcm file, the sequence of events is expected.

// UNSUPPORTED: system-windows, target={{.*}}-zos{{.*}}
// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: sed -e "s|DIR|%/t|g" %t/cdb.json.template > %t/cdb.json

// RUN: clang-scan-deps -compilation-database %t/cdb.json \
// RUN:   -format experimental-full -log-path=%t/scan.log -j 2 -o %t/deps.json

// Verify both TUs were scanned.
// RUN: FileCheck %s --check-prefix=TU1 < %t/scan.log
// RUN: FileCheck %s --check-prefix=TU2 < %t/scan.log

// TU1: starting scanning command:{{.*}}tu1.c
// TU1: finished scanning command:{{.*}}tu1.c

// TU2: starting scanning command:{{.*}}tu2.c
// TU2: finished scanning command:{{.*}}tu2.c

// Even if both threads miss the cache for the shared module A before either
// builds it, double-checked locking under A's lock ensures A is compiled and
// written exactly once, just like B (imported by a single TU).
// RUN: grep -c "pcm_compile:.*/A-[^/]*\.pcm" %t/scan.log \
// RUN:   | FileCheck %s --check-prefix=COMPILEA
// RUN: grep -c "pcm_write:.*/A-[^/]*\.pcm" %t/scan.log \
// RUN:   | FileCheck %s --check-prefix=WRITEA
// COMPILEA: {{^1$}}
// WRITEA: {{^1$}}

// RUN: grep -c "pcm_compile:.*/B-[^/]*\.pcm" %t/scan.log \
// RUN:   | FileCheck %s --check-prefix=COMPILEB
// RUN: grep -c "pcm_write:.*/B-[^/]*\.pcm" %t/scan.log \
// RUN:   | FileCheck %s --check-prefix=WRITEB
// COMPILEB: {{^1$}}
// WRITEB: {{^1$}}

// Grow A.h and re-scan with two threads: A must again be compiled and written
// exactly once, while unchanged B is not rebuilt.
// RUN: echo "void a2(void);" >> %t/A.h
// RUN: clang-scan-deps -compilation-database %t/cdb.json \
// RUN:   -format experimental-full -log-path=%t/scan2.log -j 2 -o %t/deps2.json
// RUN: grep -c "pcm_compile:.*/A-[^/]*\.pcm" %t/scan2.log \
// RUN:   | FileCheck %s --check-prefix=COMPILEA
// RUN: grep -c "pcm_write:.*/A-[^/]*\.pcm" %t/scan2.log \
// RUN:   | FileCheck %s --check-prefix=WRITEA
// RUN: not grep "pcm_compile:.*/B-[^/]*\.pcm" %t/scan2.log
// RUN: not grep "pcm_write:.*/B-[^/]*\.pcm" %t/scan2.log

// The timestamp records when a worker last validated a module's inputs in this
// build session. Both threads can notice the shared module A is unvalidated
// before either records it, so each may validate and record it: A's timestamp
// is written once or twice. B (imported by a single TU) is always written once.
// The per-module ordering is checked by ASEQ/BSEQ below.
// RUN: grep -c "timestamp_write:.*/A-[^/]*\.pcm" %t/scan.log \
// RUN:   | FileCheck %s --check-prefix=TSA
// RUN: grep -c "timestamp_write:.*/B-[^/]*\.pcm" %t/scan.log \
// RUN:   | FileCheck %s --check-prefix=TSB
// TSA: {{^[12]$}}
// TSB: {{^1$}}

// Verify A's pcm is written before B's pcm.
// RUN: grep "pcm_write:" %t/scan.log | FileCheck %s --check-prefix=WRITEORDER
// WRITEORDER: pcm_write: {{.*}}/A-{{[^/]*}}.pcm
// WRITEORDER-NEXT: pcm_write: {{.*}}/B-{{[^/]*}}.pcm

// Check the correct sequence for building module A.
// RUN: grep "/A-[^/]*\.pcm" %t/scan.log | FileCheck %s --check-prefix=ASEQ
// ASEQ: timestamp_read: {{.*}}/A-{{[^/]*}}.pcm
// ASEQ: pcm_write: {{.*}}/A-{{[^/]*}}.pcm
// ASEQ: timestamp_write: {{.*}}/A-{{[^/]*}}.pcm
// ASEQ: pcm_add_built: {{.*}}/A-{{[^/]*}}.pcm
// ASEQ: pcm_finalized: {{.*}}/A-{{[^/]*}}.pcm

// Check the correct sequence for building module B.
// RUN: grep "/B-[^/]*\.pcm" %t/scan.log | FileCheck %s --check-prefix=BSEQ
// BSEQ: timestamp_read: {{.*}}/B-{{[^/]*}}.pcm
// BSEQ: pcm_write: {{.*}}/B-{{[^/]*}}.pcm
// BSEQ: timestamp_write: {{.*}}/B-{{[^/]*}}.pcm
// BSEQ: pcm_add_built: {{.*}}/B-{{[^/]*}}.pcm
// BSEQ: pcm_finalized: {{.*}}/B-{{[^/]*}}.pcm

//--- cdb.json.template
[{
  "directory": "DIR",
  "command": "clang -fsyntax-only DIR/tu1.c -fmodules -fimplicit-module-maps -fmodules-cache-path=DIR/cache -fbuild-session-timestamp=1 -fmodules-validate-once-per-build-session",
  "file": "DIR/tu1.c"
},
{
  "directory": "DIR",
  "command": "clang -fsyntax-only DIR/tu2.c -fmodules -fimplicit-module-maps -fmodules-cache-path=DIR/cache -fbuild-session-timestamp=1 -fmodules-validate-once-per-build-session",
  "file": "DIR/tu2.c"
}]

//--- module.modulemap
module A { header "A.h" }
module B { header "B.h" }

//--- A.h
void a(void);

//--- B.h
void b(void);

//--- tu1.c
#include "A.h"
void foo(void) { a(); }

//--- tu2.c
#include "A.h"
#include "B.h"
void bar(void) { b(); }
