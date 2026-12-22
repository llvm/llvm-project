// Check -ftime-report/-ftime-report= output
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report %s -o /dev/null 2>&1 | \
// RUN:     FileCheck %s --check-prefixes=TIME,NPM
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report %s -o /dev/null \
// RUN:     -mllvm -info-output-file=%t
// RUN: cat %t | FileCheck %s --check-prefixes=TIME,NPM
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report=per-pass %s -o /dev/null 2>&1 | \
// RUN:     FileCheck %s --check-prefixes=TIME,NPM
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report=per-pass-run %s -o /dev/null 2>&1 | \
// RUN:     FileCheck %s --check-prefixes=TIME,NPM-PER-INVOKE
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report-json %s -o /dev/null 2>&1 | \
// RUN:     FileCheck %s --check-prefixes=JSON
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report=per-pass-run -ftime-report-json %s -o /dev/null 2>&1 | \
// RUN:     FileCheck %s --check-prefixes=JSON-PER-INVOKE
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report-json %s -o /dev/null \
// RUN:     -mllvm -info-output-file=%t
// RUN: cat %t | FileCheck %s --check-prefixes=JSON
// Check that -stats-file-timers only outputs pass time info in the stats file
// and not stderr.
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     %s -o /dev/null \
// RUN:     -stats-file=%t -stats-file-timers 2>&1 | count 0
// RUN: FileCheck %s -input-file=%t -check-prefixes=JSON
// Check -cc1 -ftime-report-json-dir=<dir> writes JSON with filename to the directory (preserving '%' in dir paths).
// RUN: rm -rf %t.cc1%%2Fdir
// RUN: %clang_cc1 -emit-obj -O1 \
// RUN:     -ftime-report-json-dir=%t.cc1%%2Fdir %s -o /dev/null 2>&1 | count 0
// RUN: cat %t.cc1%%2Fdir/time-passes-*.time.json | FileCheck %s -check-prefixes=JSON
// Check driver directory output for both -save-stats-dir= and -ftime-report-json-dir=.
// RUN: rm -rf %t.dir
// RUN: %clang -emit-llvm -c -O1 -save-stats-dir=%t.dir -ftime-report-json-dir=%t.dir %s -o /dev/null 2>&1 | count 0
// RUN: cat %t.dir/time-passes-*.time.json | FileCheck %s --check-prefixes=JSON
// RUN: cat %t.dir/time-passes-*.stats | FileCheck %s --check-prefixes=STATS-DIR

// TIME: Pass execution timing report
// TIME: Total Execution Time:
// TIME: Name
// NPM-PER-INVOKE-DAG:   InstCombinePass #
// NPM-PER-INVOKE-DAG:   InstCombinePass #
// NPM-PER-INVOKE-DAG:   InstCombinePass #
// NPM-NOT:   InstCombinePass #
// NPM:       InstCombinePass{{$}}
// NPM-NOT:   InstCombinePass #
// TIME: Total{{$}}
// JSON:{
// JSON: "file": "{{.*}}time-passes.c",
// JSON: "time.pass.InstCombinePass.wall": {{.*}},
// JSON: "time.pass.InstCombinePass.user": {{.*}},
// JSON: "time.pass.InstCombinePass.sys": {{.*}},
// JSON:}
// STATS-DIR:{
// STATS-DIR: "file": "{{.*}}time-passes.c",
// STATS-DIR: "time.pass.InstCombinePass.wall": {{.*}},
// STATS-DIR:}
// JSON-PER-INVOKE:{
// JSON-PER-INVOKE: "file": "{{.*}}time-passes.c",
// JSON-PER-INVOKE-NOT: "time.pass.InstCombinePass.wall":
// JSON-PER-INVOKE-DAG: "time.pass.InstCombinePass_1.wall": {{.*}},
// JSON-PER-INVOKE-DAG: "time.pass.InstCombinePass_2.wall": {{.*}},
// JSON-PER-INVOKE-DAG: "time.pass.InstCombinePass_3.wall": {{.*}},
// JSON-PER-INVOKE:}

int foo(int x, int y) { return x + y; }
