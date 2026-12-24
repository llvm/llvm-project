// REQUIRES: zlib

// Basic profile test for continuous serial mode with compression

// RUN: %clang_profgen -o %t -O3 %s -lz
// RUN: env LLVM_PROFILE_FILE=%t%%s%%c.profraw %run %t 2>&1 | %python %S/../Inputs/extract_profraw.py -z 1
// RUN: llvm-profdata merge -o %t.profdata %t.profraw
// RUN: llvm-profdata show --all-functions %t.profdata | FileCheck %s --check-prefix=PROFCNT
// RUN: %clang_profuse=%t.profdata -o - -S -emit-llvm %s | FileCheck %s --check-prefix=COMMON --check-prefix=ORIG
//
// Test that all three functions have counters in the profile.
// PROFCNT-DAG: begin
// PROFCNT-DAG: end
// PROFCNT-DAG: main
// PROFCNT: Functions shown: 3
// PROFCNT: Total functions: 3

int begin(int i) {
  // COMMON: br i1 %{{.*}}, label %{{.*}}, label %{{.*}}, !prof ![[PD1:[0-9]+]]
  if (i)
    return 0;
  return 1;
}

int end(int i) {
  // COMMON: br i1 %{{.*}}, label %{{.*}}, label %{{.*}}, !prof ![[PD2:[0-9]+]]
  if (i)
    return 0;
  return 1;
}

int main(int argc, const char *argv[]) {
  begin(0);
  end(1);

  // COMMON: br i1 %{{.*}}, label %{{.*}}, label %{{.*}}, !prof ![[PD2:[0-9]+]]
  if (argc)
    return 0;
  return 1;
}

// ORIG: ![[PD1]] = !{!"branch_weights", i32 1, i32 2}
// ORIG: ![[PD2]] = !{!"branch_weights", i32 2, i32 1}
