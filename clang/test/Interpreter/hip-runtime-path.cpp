// REQUIRES: amdgpu-registered-target, x86_64-linux
//
// Check how clang-repl picks the HIP runtime. Each stub libamdhip64.so prints
// where it was loaded from when it is loaded.
//
// RUN: rm -rf %t && split-file %s %t
// RUN: mkdir -p %t/sdk/lib %t/empty-sdk/lib %t/ldpath
// RUN: %clang -fPIC -shared %t/stub.c -DLOCATION='"sdk"' \
// RUN:     -o %t/sdk/lib/libamdhip64.so --target=x86_64-linux-gnu
// RUN: %clang -fPIC -shared %t/stub.c -DLOCATION='"ldpath"' \
// RUN:     -o %t/ldpath/libamdhip64.so --target=x86_64-linux-gnu
//
// Case 1: the ROCm installation selected by the config file has the runtime,
// so it is loaded from there and LD_LIBRARY_PATH is not used.
// RUN: env LD_LIBRARY_PATH=%t/ldpath:%ld_library_path \
// RUN:     clang-repl -hip --offload-arch=gfx1100 -Xcc=--config=%t/sdk.cfg \
// RUN:     < /dev/null 2>&1 | FileCheck %s --check-prefix=SDK
// SDK: loaded from sdk
//
// Case 2: the selected installation does not have the runtime, so it is loaded
// by name and found through LD_LIBRARY_PATH.
// RUN: env LD_LIBRARY_PATH=%t/ldpath:%ld_library_path \
// RUN:     clang-repl -hip --offload-arch=gfx1100 -Xcc=--config=%t/empty-sdk.cfg \
// RUN:     < /dev/null 2>&1 | FileCheck %s --check-prefix=LDPATH
// LDPATH: loaded from ldpath

//--- sdk.cfg
--rocm-path=<CFGDIR>/sdk
-nogpulib
-nogpuinc

//--- empty-sdk.cfg
--rocm-path=<CFGDIR>/empty-sdk
-nogpulib
-nogpuinc

//--- stub.c
#include <stdio.h>
__attribute__((constructor)) static void report(void) {
  fputs("loaded from " LOCATION "\n", stderr);
}
