// /Fo and /o name a single object, so each offload arch's device object must
// get its own path, both for temporary files and with -save-temps. Otherwise
// every arch's device object collides on the /Fo path and the packager embeds
// the same object for every arch.

// RUN: %clang_cl -### --target=x86_64-pc-windows-msvc -x hip \
// RUN:   --offload-arch=gfx900 --offload-arch=gfx90a:xnack+ \
// RUN:   /clang:-nogpuinc /clang:-nogpulib -c /Foout.obj -- %s 2>&1 \
// RUN:   | FileCheck %s
// RUN: %clang_cl -### --target=x86_64-pc-windows-msvc -x hip \
// RUN:   --offload-arch=gfx900 --offload-arch=gfx90a:xnack+ \
// RUN:   /clang:-nogpuinc /clang:-nogpulib -c /Foout.obj /clang:-save-temps \
// RUN:   -- %s 2>&1 | FileCheck %s
// RUN: %clang_cl -### --target=x86_64-pc-windows-msvc -x hip \
// RUN:   --offload-arch=gfx900 --offload-arch=gfx90a:xnack+ \
// RUN:   /clang:-nogpuinc /clang:-nogpulib -c /oout.obj /clang:-save-temps \
// RUN:   -- %s 2>&1 | FileCheck %s

// CHECK: "-cc1" "-triple" "amdgpu9.00-amd-amdhsa"{{.*}} "-o" "[[GFX900_OBJ:[^"]*gfx900[^"]*\.obj]]"
// CHECK: "-cc1" "-triple" "amdgpu9.0a-amd-amdhsa"{{.*}} "-o" "[[GFX90A_OBJ:[^"]*gfx90a@xnack\+[^"]*\.obj]]"
// CHECK: llvm-offload-binary
// CHECK-SAME: "--image=file=[[GFX900_OBJ]],triple=amdgpu9.00-amd-amdhsa,arch=gfx900,kind=hip"
// CHECK-SAME: "--image=file=[[GFX90A_OBJ]],triple=amdgpu9.0a-amd-amdhsa,arch=gfx90a:xnack+,kind=hip"
// CHECK: "-triple" "x86_64-pc-windows-msvc{{[^"]*}}"{{.*}} "-o" "out.obj"
