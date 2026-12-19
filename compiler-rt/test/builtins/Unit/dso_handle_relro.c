// REQUIRES: crt, objdump

// The value of __dso_handle never changes after dynamic relocation, so it
// belongs in a section that is read-only at run time, not in writable data.

// RUN: %objdump --syms %crtbegin | FileCheck %s

// CHECK: {{\.data\.rel\.ro|\.rodata}}{{.*}} __dso_handle
