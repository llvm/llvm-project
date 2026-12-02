// RUN: %clang_cc1 -triple powerpc64-ibm-aix-xcoff -target-cpu pwr7 -mdefault-visibility-export-mapping=all -emit-llvm %s -o - | FileCheck %s
//
// target_clones versions have internal linkage on AIX, so they must not get a
// DLL storage class from -mdefault-visibility-export-mapping.

int __attribute__((target_clones("cpu=power10, default"))) foo(void) { return 0; }
int bar(void) { return foo(); }

// CHECK: define internal signext i32 @foo.cpu_pwr10()
// CHECK: define internal signext i32 @foo.default()
// CHECK: define internal ptr @foo.resolver()
// CHECK: define dllexport signext i32 @bar()
