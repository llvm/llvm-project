// Check the dlfcn-jit.h APIs' error reporting in JIT'd code: when dlopen,
// dlsym, or dlclose fails, it should return its POSIX failure value and record
// a message for orc_rt_dlerror to return. dladdr's not-found result isn't a
// failure, so it should leave orc_rt_dlerror alone.
//
// The inputs (a path that doesn't exist, handles that dlopen never returned,
// and a stack address) don't refer to anything loaded, so this test doesn't
// need a working loader.
//
// Null results are printed as "null" rather than with %p, whose output for null
// varies between C libraries.
//
// REQUIRES: dlfcn-loader-adapter
//
// RUN: %{cc} %{orc-rt-cflags} -c -o %t.o %s
// RUN: %{obj-jit} %{jit-platform} -show-jit-result %t.o 2>&1 | FileCheck %s

// CHECK: dlopen handle = null
// CHECK: dlopen error: 'dlopen(lib-doesn't-exist.dylib, 0): no such file'
// CHECK: dlsym result = null
// CHECK: dlsym error: 'dlsym({{0x[0-9a-f]+}}, no-such-symbol): invalid handle'
// CHECK: dlclose result = -1
// CHECK: dlclose error: 'dlclose(0x0): invalid handle'
// CHECK: dladdr result = 0
// CHECK: dladdr error: '<NULL>'

#include "orc-rt-c/spire/sys/posix/dlfcn-jit.h"

#include <stdio.h>

int main(void) {
  // Check that dlopen reports failure for a path that doesn't exist.
  {
    void *H = orc_rt_dlopen("lib-doesn't-exist.dylib", 0);
    printf("dlopen handle = %s\n", H ? "non-null" : "null");
    const char *ErrMsg = orc_rt_dlerror();
    printf("dlopen error: '%s'\n", ErrMsg ? ErrMsg : "<NULL>");
  }

  // Check that dlsym reports failure for a handle that dlopen never returned
  // (here, a stack address). This can't use a null handle: null is
  // RTLD_DEFAULT on some platforms (e.g. glibc), where it's a valid handle.
  {
    int NotAHandle = 0;
    void *Sym = orc_rt_dlsym(&NotAHandle, "no-such-symbol");
    printf("dlsym result = %s\n", Sym ? "non-null" : "null");
    const char *ErrMsg = orc_rt_dlerror();
    printf("dlsym error: '%s'\n", ErrMsg ? ErrMsg : "<NULL>");
  }

  // Check that dlclose reports failure for a null handle (which, unlike for
  // dlsym, is never a special handle for dlclose).
  {
    int Result = orc_rt_dlclose(0);
    printf("dlclose result = %i\n", Result);
    const char *ErrMsg = orc_rt_dlerror();
    printf("dlclose error: '%s'\n", ErrMsg ? ErrMsg : "<NULL>");
  }

  // Check that dladdr reports an address outside any image (here, a stack
  // address) as not found, without setting an error: unlike the operations
  // above, dladdr's not-found result isn't a failure.
  {
    orc_rt_Dl_info Info = {0};
    int Result = orc_rt_dladdr(&Info, &Info);
    printf("dladdr result = %i\n", Result);
    const char *ErrMsg = orc_rt_dlerror();
    printf("dladdr error: '%s'\n", ErrMsg ? ErrMsg : "<NULL>");
  }

  return 0;
}
