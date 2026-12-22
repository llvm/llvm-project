// Check that -ftime-report flag is passed to compiler. The value of the flag
// is only diagnosed in the compiler for simplicity since this is a dev option.
// RUN: %clang -### -c -ftime-report %s 2>&1 | FileCheck %s
// RUN: %clang -### -c -ftime-report=per-pass %s 2>&1 | FileCheck %s -check-prefix=PER-PASS
// RUN: %clang -### -c -ftime-report=per-pass-run %s 2>&1 | FileCheck %s -check-prefix=PER-PASS-INVOKE
// RUN: %clang -### -c -ftime-report=unknown %s 2>&1 | FileCheck %s -check-prefix=UNKNOWN

// CHECK:            "-ftime-report"
// PER-PASS:         "-ftime-report=per-pass"
// PER-PASS-INVOKE:  "-ftime-report=per-pass-run"
// UNKNOWN:          "-ftime-report=unknown"

// RUN: %clang -### -c -ftime-report-json %s 2>&1 | FileCheck %s -check-prefix=JSON
// JSON: "-ftime-report-json"

// RUN: %clang -### -c -ftime-report-json-dir=timedir %s 2>&1 | FileCheck %s -check-prefix=JSON-DIR
// RUN: env CLANG_TIME_REPORT_DIR=timedir %clang -### -c %s 2>&1 | FileCheck %s -check-prefix=JSON-DIR
// JSON-DIR: "-ftime-report-json-dir=timedir"

// RUN: %clang -target x86_64-apple-darwin -### -flto -ftime-report-json-dir=timedir -o app %s 2>&1 | FileCheck %s -check-prefix=DARWIN-LTO
// DARWIN-LTO: "-ftime-report-json-dir=timedir"
// DARWIN-LTO: "-mllvm" "--lto-time-report-dir=timedir"
// DARWIN-LTO: "-mllvm" "-time-passes"

// RUN: %clang --target=x86_64-unknown-linux -### -flto -ftime-report-json-dir=timedir -o app %s 2>&1 | FileCheck %s -check-prefix=LINUX-LTO
// LINUX-LTO: "-ftime-report-json-dir=timedir"
// LINUX-LTO: "-plugin-opt=-lto-time-report-dir=timedir"
// LINUX-LTO: "-plugin-opt=-time-passes"
