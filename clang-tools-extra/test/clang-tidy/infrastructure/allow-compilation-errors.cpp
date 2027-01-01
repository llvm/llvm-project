// RUN: rm -rf %t && split-file %s %t
// RUN: cd %t

// Test that checks are skipped only on the file with compiler errors.
// RUN: not clang-tidy valid.cpp compile-error.cpp -checks='-*,misc-explicit-constructor' 2>&1 | FileCheck %s -check-prefix=SKIP -implicit-check-not=warning:
// SKIP:       compile-error.cpp:2:1: error: unknown type name 'unknown_type' [clang-diagnostic-error]
// SKIP:       valid.cpp:1:18: warning: single-argument constructors must be marked explicit
// SKIP:       File '{{.*}}compile-error.cpp' was skipped due to compiler errors.
// SKIP-NEXT:  Use -allow-compilation-errors to run checks anyway.
// SKIP-EMPTY:
// SKIP-NEXT:  Found compiler error(s).

// Test that '--quiet' hides the message about skipped files.
// RUN: not clang-tidy compile-error.cpp -checks='-*,misc-explicit-constructor' --quiet 2>&1 | FileCheck %s -check-prefix=QUIET
// QUIET:     compile-error.cpp:2:1: error: unknown type name 'unknown_type' [clang-diagnostic-error]
// QUIET-NOT: was skipped

// Test that '--allow-compilation-errors' runs checks despite compiler errors.
// RUN: not clang-tidy compile-error.cpp -checks='-*,misc-explicit-constructor' --allow-compilation-errors 2>&1 | FileCheck %s -check-prefix=ALLOW
// RUN: not %run_clang_tidy compile-error.cpp -checks='-*,misc-explicit-constructor' -allow-compilation-errors 2>&1 | FileCheck %s -check-prefix=ALLOW
// RUN: not diff -U0 /dev/null compile-error.cpp | not %clang_tidy_diff -checks='-*,misc-explicit-constructor' -allow-compilation-errors -- 2>&1 | FileCheck %s -check-prefix=ALLOW
// ALLOW:     compile-error.cpp:1:18: warning: single-argument constructors must be marked explicit
// ALLOW:     compile-error.cpp:2:1: error: unknown type name 'unknown_type' [clang-diagnostic-error]
// ALLOW-NOT: was skipped

// Test that warnings promoted to errors do not cause the file to be skipped.
// RUN: not clang-tidy warning-as-error.cpp -checks='-*,misc-explicit-constructor' 2>&1 | FileCheck %s -check-prefix=WARNING-AS-ERROR
// WARNING-AS-ERROR:     warning-as-error.cpp:1:18: warning: single-argument constructors must be marked explicit
// WARNING-AS-ERROR:     warning-as-error.cpp:2:18: error: {{.*}} [clang-diagnostic-c++11-narrowing]
// WARNING-AS-ERROR:     warning-as-error.cpp:3:16: error: {{.*}} [clang-diagnostic-unused-variable]
// WARNING-AS-ERROR-NOT: was skipped

// Test that warnings promoted to fatal errors cause the file to be skipped.
// RUN: not clang-tidy warning-as-error.cpp -checks='-*,misc-explicit-constructor' --extra-arg=-Wfatal-errors 2>&1 | FileCheck %s -check-prefix=WARNING-AS-FATAL -implicit-check-not=warning:
// WARNING-AS-FATAL: warning-as-error.cpp:2:18: error: {{.*}} [clang-diagnostic-c++11-narrowing]
// WARNING-AS-FATAL: File '{{.*}}warning-as-error.cpp' was skipped due to compiler errors.

//--- compile_commands.json
[
  {"directory": ".", "file": "valid.cpp", "command": "clang++ -c valid.cpp"},
  {"directory": ".", "file": "compile-error.cpp", "command": "clang++ -c compile-error.cpp"},
  {"directory": ".", "file": "compile-error.cpp", "command": "clang++ -O2 -c compile-error.cpp"},
  {"directory": ".", "file": "warning-as-error.cpp", "command": "clang++ -Werror=unused-variable -c warning-as-error.cpp"}
]
//--- valid.cpp
class Implicit { Implicit(int i); };
//--- compile-error.cpp
class Implicit { Implicit(int i); };
unknown_type f();
//--- warning-as-error.cpp
class Implicit { Implicit(int i); };
int narrowing = {1.5};
void f() { int unused; }
