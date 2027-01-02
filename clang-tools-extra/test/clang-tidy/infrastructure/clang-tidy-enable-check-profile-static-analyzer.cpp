// REQUIRES: static-analyzer
// RUN: rm -rf %t
// RUN: split-file %s %t
// RUN: cd %t

// RUN: clang-tidy -enable-check-profile -checks='-*,clang-analyzer-core.DivideZero,readability-function-size' a.cpp -- 2>&1 | FileCheck --match-full-lines --check-prefix=CHECK-ONE %s

// CHECK-ONE: {{.*}}  --- Name ---
// CHECK-ONE-DAG: {{.*}}  clang-static-analyzer
// CHECK-ONE-DAG: {{.*}}  readability-function-size
// CHECK-ONE: {{.*}}  Total
// CHECK-ONE-NOT: {{.*}}  --- Name ---
// CHECK-ONE: {{.*}}a.cpp:3:12: warning: Division by zero [clang-analyzer-core.DivideZero]

// RUN: clang-tidy -enable-check-profile -checks='-*,clang-analyzer-core.DivideZero,readability-function-size' a.cpp b.cpp -- 2>&1 | FileCheck --match-full-lines --check-prefix=CHECK-TWO %s

// CHECK-TWO: {{.*}}  --- Name ---
// CHECK-TWO-DAG: {{.*}}  clang-static-analyzer
// CHECK-TWO-DAG: {{.*}}  readability-function-size
// CHECK-TWO: {{.*}}  Total
// CHECK-TWO: {{.*}}  --- Name ---
// CHECK-TWO-DAG: {{.*}}  clang-static-analyzer
// CHECK-TWO-DAG: {{.*}}  readability-function-size
// CHECK-TWO: {{.*}}  Total
// CHECK-TWO-NOT: {{.*}}  --- Name ---
// CHECK-TWO: {{.*}}a.cpp:3:12: warning: Division by zero [clang-analyzer-core.DivideZero]
// CHECK-TWO: {{.*}}b.cpp:3:12: warning: Division by zero [clang-analyzer-core.DivideZero]

// RUN: %run_clang_tidy -enable-check-profile -checks='-*,clang-analyzer-core.DivideZero,readability-function-size' a.cpp b.cpp 2>&1 | FileCheck --match-full-lines --check-prefix=CHECK-SUM %s

// CHECK-SUM-DAG: {{.*}}a.cpp:3:12: warning: Division by zero [clang-analyzer-core.DivideZero]
// CHECK-SUM-DAG: {{.*}}b.cpp:3:12: warning: Division by zero [clang-analyzer-core.DivideZero]
// CHECK-SUM: {{.*}}  --- Name ---
// CHECK-SUM-DAG: {{.*}}  clang-static-analyzer
// CHECK-SUM-DAG: {{.*}}  readability-function-size
// CHECK-SUM: {{.*}}  Total
// CHECK-SUM-NOT: {{.*}}  --- Name ---

//--- a.cpp
int a() {
  int Zero = 0;
  return 1 / Zero;
}

//--- b.cpp
int b() {
  int Zero = 0;
  return 1 / Zero;
}

//--- compile_commands.json
[
  {"directory": ".", "command": "clang++ -c a.cpp", "file": "a.cpp"},
  {"directory": ".", "command": "clang++ -c b.cpp", "file": "b.cpp"}
]
