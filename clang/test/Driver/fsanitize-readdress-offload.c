// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -fopenmp=libomp --offload-arch=gfx908 -fsanitize=readdress -nogpuinc \
// RUN:     --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-OPENMP
// CHECK-OPENMP-DAG: "--device-compiler=amdgpu-amd-amdhsa=-fsanitize=readdress"
// CHECK-OPENMP-DAG: "--whole-archive" "{{[^"]*}}x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan-preinit.a" "--no-whole-archive"
// CHECK-OPENMP-DAG: "--whole-archive" "{{[^"]*}}x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan.a" "--no-whole-archive"

// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -x hip --offload-arch=gfx908 -Xarch_device -fsanitize=readdress \
// RUN:     -nogpuinc -nogpulib --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-XARCH-DEV
// CHECK-XARCH-DEV-DAG: "--whole-archive" "{{[^"]*}}x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan-preinit.a" "--no-whole-archive"
// CHECK-XARCH-DEV-DAG: "--whole-archive" "{{[^"]*}}x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan.a" "--no-whole-archive"

// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -x hip --offload-arch=gfx908 -fsanitize=readdress \
// RUN:     -fPIC -shared -nogpuinc -nogpulib --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-SHARED
// CHECK-SHARED-NOT: x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan

// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -x hip --offload-arch=gfx908 -fsanitize=readdress -shared-libsan \
// RUN:     -nogpuinc -nogpulib --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-SHARED-RT \
// RUN:       --implicit-check-not=x86_64-unknown-linux-gnu{{.}}libclang_rt.reasan.a
// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -x hip --offload-arch=gfx908 -Xarch_device -fsanitize=readdress \
// RUN:     -shared-libsan -nogpuinc -nogpulib --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-SHARED-RT \
// RUN:       --implicit-check-not=x86_64-unknown-linux-gnu{{.}}libclang_rt.reasan.a
// CHECK-SHARED-RT: "{{[^"]*}}x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan.so"
// CHECK-SHARED-RT: "--whole-archive" "{{[^"]*}}x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan-preinit.a" "--no-whole-archive"

// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -x hip --offload-arch=gfx908 -fsanitize=readdress -shared-libsan \
// RUN:     -fPIC -shared -nogpuinc -nogpulib --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-SHARED-DSO \
// RUN:       --implicit-check-not=reasan-preinit \
// RUN:       --implicit-check-not=x86_64-unknown-linux-gnu{{.}}libclang_rt.reasan.a
// CHECK-SHARED-DSO: "{{[^"]*}}x86_64-unknown-linux-gnu{{/|\\\\}}libclang_rt.reasan.so"

// RUN: %clang -no-canonical-prefixes -### --target=amdgcn-amd-amdhsa -mcpu=gfx908 \
// RUN:     -nogpulib -fsanitize=readdress -Xlinker -lc \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-DEVICE
//      CHECK-DEVICE: ld.lld
//  CHECK-DEVICE-NOT: reasan-preinit
// CHECK-DEVICE-SAME: "--whole-archive" "{{[^"]*}}amdgpu-amd-amdhsa{{/|\\\\}}libclang_rt.reasan.a" "--no-whole-archive"
// CHECK-DEVICE-SAME: "-lc"

// RUN: %clang -no-canonical-prefixes -### --target=amdgcn-amd-amdhsa -mcpu=gfx908 \
// RUN:     -nogpulib -fsanitize=readdress -shared-libsan -Xlinker -lc \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-DEVICE --implicit-check-not=reasan.so

// RUN: %clang -no-canonical-prefixes -### -x hip --offload-arch=gfx908 \
// RUN:     --offload-device-only -fsanitize=readdress -nogpuinc -nogpulib \
// RUN:     --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-HIP
//      CHECK-HIP: lld
// CHECK-HIP-SAME: "--whole-archive"
// CHECK-HIP-SAME: "{{[^"]*}}amdgpu-amd-amdhsa{{/|\\\\}}libclang_rt.reasan.a"

// RUN: %clang -no-canonical-prefixes -### -x hip --offload-arch=gfx908 \
// RUN:     --offload-device-only -fsanitize=readdress -fno-sanitize-link-runtime \
// RUN:     -nogpuinc -nogpulib --rocm-path=%S/Inputs/rocm \
// RUN:     -resource-dir=%S/Inputs/resource_dir_with_amdgpu_per_target_subdir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-HIP-NO-LINK
//     CHECK-HIP-NO-LINK: lld
// CHECK-HIP-NO-LINK-NOT: libclang_rt.reasan

// The device flag is forwarded even without any device sanitizer runtime.
// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -fopenmp=libomp --offload-arch=gfx908 -fsanitize=readdress -nogpuinc \
// RUN:     --rocm-path=%S/Inputs/rocm -resource-dir=%S/Inputs/resource_dir %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-FORWARD
// RUN: %clang -no-canonical-prefixes -### --target=x86_64-unknown-linux-gnu \
// RUN:     -fopenmp=libomp --offload-arch=gfx908 -Xarch_device -fsanitize=readdress \
// RUN:     -nogpuinc --rocm-path=%S/Inputs/rocm -resource-dir=%S/Inputs/resource_dir \
// RUN:     %s 2>&1 | FileCheck %s --check-prefix=CHECK-FORWARD
// CHECK-FORWARD: "--device-compiler=amdgpu-amd-amdhsa=-fsanitize=readdress"

int main(void) { return 0; }
