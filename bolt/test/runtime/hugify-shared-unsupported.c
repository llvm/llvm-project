// Check that --hugify rejects the inputs in which it cannot install the hook
// of the hugify runtime library, each with an error that says why.

#ifdef LIB
// A data object that can be named as DT_INIT. Its use in my_init gives the
// text of the library a relocation: without one, llvm-bolt treats a library
// as linked without relocations.
int not_a_function;
void my_init(void) { ++not_a_function; }
#if defined(EXPORTED_CTOR)
// With default visibility, the .init_array entry of this constructor is
// resolved by the dynamic loader by name.
__attribute__((constructor)) void exported_ctor(void) {}
#elif !defined(NO_CTOR)
__attribute__((constructor)) static void ctor(void) {}
#endif
#else
// The constructor gives the executable an .init_array section, whatever the
// start files contain.
__attribute__((constructor)) static void ctor(void) {}
int main(void) { return 0; }
#endif

/*
REQUIRES: system-linux,bolt-runtime,target={{(x86_64|aarch64|arm64)-.*}}

## A library with neither DT_INIT nor .init_array cannot be hooked.
RUN: %clang %cflags -DLIB -DNO_CTOR -fpic -shared -nostartfiles %s \
RUN:   -o %t.none.so -Wl,-q
RUN: not llvm-bolt %t.none.so --lite=0 -o %t.none.bolt.so --hugify 2>&1 \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-NONE

## DT_INIT has to be the address of a function, and an explicitly selected
## .init_array hook needs DT_INIT_ARRAY.
RUN: %clang %cflags -DLIB -DNO_CTOR -fpic -shared -nostartfiles %s \
RUN:   -o %t.data.so -Wl,-q -Wl,-init,not_a_function
RUN: not llvm-bolt %t.data.so --lite=0 -o %t.data.bolt.so --hugify 2>&1 \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-NO-FUNCTION
RUN: not llvm-bolt %t.data.so --lite=0 -o %t.data.bolt.so --hugify \
RUN:   --runtime-lib-init-hook=init_array 2>&1 \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-NO-ARRAY

## The .init_array hook cannot keep the lookup of the dynamic loader for its
## first entry: the loader may choose a definition outside the library. It is
## rejected when it is selected, and as the fallback of a library without
## DT_INIT.
RUN: %clang %cflags -DLIB -DEXPORTED_CTOR -fpic -shared -nostartfiles %s \
RUN:   -o %t.exported.so -Wl,-q -Wl,-init,my_init
RUN: not llvm-bolt %t.exported.so --lite=0 -o %t.exported.bolt.so --hugify \
RUN:   --runtime-lib-init-hook=init_array 2>&1 \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-LOOKUP
RUN: %clang %cflags -DLIB -DEXPORTED_CTOR -fpic -shared -nostartfiles %s \
RUN:   -o %t.exported.noinit.so -Wl,-q
RUN: not llvm-bolt %t.exported.noinit.so --lite=0 --hugify \
RUN:   -o %t.exported.noinit.bolt.so 2>&1 \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-LOOKUP

## A shared library has to be linked with relocations, and so has any binary
## for the .init_array hook.
RUN: %clang %cflags -DLIB -fpic -shared %s -o %t.noreloc.so \
RUN:   -Wl,-init,my_init
RUN: not llvm-bolt %t.noreloc.so -o %t.noreloc.bolt.so --hugify 2>&1 \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-NO-RELOCS
RUN: %clang %cflags %s -o %t.exe
RUN: not llvm-bolt %t.exe -o %t.bolt.exe --hugify \
RUN:   --runtime-lib-init-hook=init_array 2>&1 \
RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-ARRAY-NO-RELOCS

CHECK-BOLT-NONE: initialization needs either DT_INIT or DT_INIT_ARRAY
CHECK-BOLT-NO-FUNCTION: hugify requires a function at start address
CHECK-BOLT-NO-ARRAY: selected init_array hook requires DT_INIT_ARRAY
CHECK-BOLT-LOOKUP: first .init_array entry is resolved by the dynamic loader
CHECK-BOLT-NO-RELOCS: --hugify on a shared library requires relocations
CHECK-BOLT-ARRAY-NO-RELOCS: init_array hook requires relocations
*/
