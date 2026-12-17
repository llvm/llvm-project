// Check that BOLT hooks the runtime library of an instrumented shared library
// through .fini_array when its first entry has a symbolic dynamic relocation.

// REQUIRES: system-linux,bolt-runtime,target=x86_64-{{.*}}

// RUN: %clang %cflags -fPIC -shared -Wl,-q %s -o %t.so
// RUN: llvm-readelf --dyn-relocations %t.so | FileCheck %s --check-prefix=IN
// RUN: llvm-bolt %t.so -o %t.bolt.so --instrument 2>&1 | FileCheck %s
// RUN: llvm-readelf --dyn-relocations %t.bolt.so \
// RUN:   | FileCheck %s --check-prefix=OUT

// IN: R_X86_64_64 {{.*}} lib_fini + 0
// CHECK: BOLT-INFO: runtime library finalization was hooked via .fini_array
// OUT-NOT: lib_fini

int Counter;

void foo(void) { Counter++; }

__attribute__((constructor)) void lib_init(void) { foo(); }

__attribute__((destructor)) void lib_fini(void) { foo(); }
