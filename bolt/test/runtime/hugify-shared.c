// Check that --hugify works on a shared library: the hugify runtime library
// is hooked through DT_INIT or the first .init_array entry, when the ELF
// entry point is zero or names a function, and loading the rewritten library
// runs each initializer as often as loading the original does. Inputs that
// --hugify rejects are in hugify-shared-unsupported.c.

#ifdef LIB
static int num_init, num_ctor;
void my_init(void) { ++num_init; }
void not_an_initializer(void) {}
#ifdef EXPORTED_CTOR
// The executable defines exported_ctor too, and the dynamic loader binds the
// .init_array entry to that definition.
__attribute__((constructor)) void exported_ctor(void) { ++num_ctor; }
#else
__attribute__((constructor)) static void ctor(void) { ++num_ctor; }
#endif
void get_counts(int *init, int *ctor) {
  *init = num_init;
  *ctor = num_ctor;
}
#else
#include <dlfcn.h>
#include <stdio.h>
static int num_exe_ctor;
void exported_ctor(void) { ++num_exe_ctor; }
int main(int argc, char **argv) {
  void *handle = dlopen(argv[1], RTLD_NOW);
  if (!handle) {
    printf("dlopen failed: %s\n", dlerror());
    return 1;
  }
  void (*get_counts)(int *, int *) =
      (void (*)(int *, int *))dlsym(handle, "get_counts");
  int init, ctor;
  get_counts(&init, &ctor);
  printf("init: %d, constructor: %d, in the executable: %d\n", init, ctor,
         num_exe_ctor);
  return 0;
}
#endif

/*
REQUIRES: system-linux,bolt-runtime,target={{(x86_64|aarch64|arm64)-.*}}

RUN: %clang %cflags %s -o %t.exe -ldl -Wl,--export-dynamic

## Most linkers set the entry point of a shared library to zero.
RUN: %clang %cflags -DLIB -fpic -shared %s -o %t.so -Wl,-q -Wl,-init,my_init \
RUN:   -Wl,-e,0
RUN: llvm-bolt %t.so --lite=0 -o %t.bolt.so --hugify \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-INIT
RUN: llvm-readelf -ds %t.bolt.so | FileCheck %s --check-prefix=CHECK-ELF-INIT
RUN: %t.exe %t.bolt.so | FileCheck %s

## The entry point may also name a function that is not the initializer.
RUN: %clang %cflags -DLIB -fpic -shared %s -o %t.entry.so -Wl,-q \
RUN:   -Wl,-init,my_init -Wl,-e,not_an_initializer
RUN: llvm-bolt %t.entry.so --lite=0 -o %t.entry.bolt.so --hugify \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-INIT
RUN: %t.exe %t.entry.bolt.so | FileCheck %s

## The first .init_array entry can be selected as the hook. Without start
## files that entry is the constructor, which then runs only if the runtime
## library continues to it.
RUN: %clang %cflags -DLIB -fpic -shared -nostartfiles %s -o %t.array.so \
RUN:   -Wl,-q -Wl,-init,my_init
RUN: llvm-bolt %t.array.so --lite=0 -o %t.array.bolt.so --hugify \
RUN:   --runtime-lib-init-hook=init_array \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-INIT-ARRAY
RUN: llvm-readelf -drs %t.array.bolt.so \
RUN:   | FileCheck %s --check-prefix=CHECK-ELF-INIT-ARRAY
RUN: %t.exe %t.array.bolt.so | FileCheck %s

## A constructor with default visibility is looked up by the dynamic loader,
## which finds the definition in the executable. The hook in DT_INIT keeps
## that lookup.
RUN: %clang %cflags -DLIB -DEXPORTED_CTOR -fpic -shared -nostartfiles %s \
RUN:   -o %t.exported.so -Wl,-q -Wl,-init,my_init
RUN: %t.exe %t.exported.so | FileCheck %s --check-prefix=CHECK-EXPORTED
RUN: llvm-bolt %t.exported.so --lite=0 -o %t.exported.bolt.so --hugify \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-INIT
RUN: %t.exe %t.exported.bolt.so | FileCheck %s --check-prefix=CHECK-EXPORTED

CHECK-BOLT-INIT: runtime library initialization was hooked via DT_INIT
CHECK-BOLT-INIT-ARRAY: initialization was hooked via .init_array entry

## DT_INIT is the start function of the runtime library.
CHECK-ELF-INIT: (INIT) 0x[[#%x,START:]]
CHECK-ELF-INIT: {{0+}}[[#%x,START]] {{.*}} __bolt_runtime_start{{$}}

## The first .init_array entry is that function; DT_INIT is the library's own.
CHECK-ELF-INIT-ARRAY-DAG: (INIT) 0x[[#%x,INIT:]]
CHECK-ELF-INIT-ARRAY-DAG: (INIT_ARRAY) 0x[[#%x,SLOT:]]
CHECK-ELF-INIT-ARRAY: {{0+}}[[#%x,SLOT]] {{.*}}_RELATIVE [[#%x,START:]]
CHECK-ELF-INIT-ARRAY-DAG: {{0+}}[[#%x,INIT]] {{.*}} my_init{{$}}
CHECK-ELF-INIT-ARRAY-DAG: {{0+}}[[#%x,START]] {{.*}} __bolt_runtime_start{{$}}

CHECK: init: 1, constructor: 1, in the executable: 0
CHECK-EXPORTED: init: 1, constructor: 0, in the executable: 1
*/
