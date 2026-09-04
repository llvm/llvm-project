// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=gfx908 \
// RUN:   -foffload-via-llvm \
// RUN:   -resource-dir %S/Inputs/resource_dir_with_per_target_subdir \
// RUN:   -x hip %s 2>&1 | FileCheck %s --check-prefix=HIP
// HIP: "-cc1" "-triple" "amdgpu9.08-amd-amdhsa-llvm"
// HIP-SAME: "-mlink-builtin-bitcode"
// HIP-SAME: "{{.*}}resource_dir_with_per_target_subdir{{/|\\\\}}lib{{/|\\\\}}amdgpu-amd-amdhsa{{/|\\\\}}libclc.bc"

// Explicit LLVM triples and CUDA source targeting AMDGPU use libclc too.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=gfx908 \
// RUN:   --offload-targets=amdgpu-amd-amdhsa-llvm -foffload-via-llvm \
// RUN:   -resource-dir %S/Inputs/resource_dir_with_per_target_subdir \
// RUN:   -x hip %s 2>&1 | FileCheck %s --check-prefix=HIP
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=gfx908 \
// RUN:   -foffload-via-llvm \
// RUN:   -resource-dir %S/Inputs/resource_dir_with_per_target_subdir \
// RUN:   -x cuda %s 2>&1 | FileCheck %s --check-prefix=HIP

// The flag also selects libclc when an explicit target has no LLVM environment.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=gfx908 \
// RUN:   --offload-targets=amdgpu-amd-amdhsa -foffload-via-llvm \
// RUN:   -resource-dir %S/Inputs/resource_dir_with_per_target_subdir \
// RUN:   -x hip %s 2>&1 | FileCheck %s --check-prefix=HIP-EXPLICIT
// HIP-EXPLICIT: "-cc1" "-triple" "amdgpu9.08-amd-amdhsa"
// HIP-EXPLICIT-SAME: "-mlink-builtin-bitcode"
// HIP-EXPLICIT-SAME: "{{.*}}resource_dir_with_per_target_subdir{{/|\\\\}}lib{{/|\\\\}}amdgpu-amd-amdhsa{{/|\\\\}}libclc.bc"

// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=gfx908 \
// RUN:   -foffload-via-llvm --no-offloadlib \
// RUN:   -resource-dir %S/Inputs/resource_dir_with_per_target_subdir \
// RUN:   -x hip %s 2>&1 | FileCheck %s --check-prefix=HIP-NO-OFFLOADLIB
// HIP-NO-OFFLOADLIB: "-cc1" "-triple" "amdgpu9.08-amd-amdhsa-llvm"
// HIP-NO-OFFLOADLIB-NOT: "-mlink-builtin-bitcode"
// HIP-NO-OFFLOADLIB-NOT: libclc.bc

// A triple alone must preserve HIP's existing behavior, even if libclc exists.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=gfx908 \
// RUN:   --offload-targets=amdgpu-amd-amdhsa-llvm -nogpuinc \
// RUN:   -resource-dir %S/Inputs/resource_dir_amdgpu_triples \
// RUN:   -x hip %s 2>&1 | FileCheck %s --check-prefix=HIP-NO-OFFLOADLIB
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=gfx908 \
// RUN:   --offload-targets=amdgpu-amd-amdhsa-llvm -nogpuinc \
// RUN:   -foffload-via-llvm -fno-offload-via-llvm \
// RUN:   -resource-dir %S/Inputs/resource_dir_amdgpu_triples \
// RUN:   -x hip %s 2>&1 | FileCheck %s --check-prefix=HIP-NO-OFFLOADLIB

// Standalone AMDGPU compilation still selects libclc from the LLVM triple.
// RUN: %clang -### --target=amdgpu9.0a-amd-amdhsa-llvm -mcpu=gfx90a \
// RUN:   -resource-dir %S/Inputs/resource_dir_amdgpu_triples \
// RUN:   -x cl %s 2>&1 | FileCheck %s --check-prefix=LLVM-ENV
// RUN: %clang -### --target=amdgpu9.0a-amd-amdhsa-llvm -mcpu=gfx90a \
// RUN:   -foffload-via-llvm -fno-offload-via-llvm \
// RUN:   -resource-dir %S/Inputs/resource_dir_amdgpu_triples \
// RUN:   -x cl %s 2>&1 | FileCheck %s --check-prefix=LLVM-ENV
// LLVM-ENV: "-cc1" "-triple" "amdgpu9.0a-amd-amdhsa-llvm"
// LLVM-ENV-SAME: "-mlink-builtin-bitcode"
// LLVM-ENV-SAME: "{{.*}}resource_dir_amdgpu_triples{{/|\\\\}}lib{{/|\\\\}}amdgpu-amd-amdhsa-llvm{{/|\\\\}}gfx90a{{/|\\\\}}libclc.bc"

// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=sm_52 \
// RUN:   -foffload-via-llvm \
// RUN:   -resource-dir %S/Inputs/resource_dir_with_per_target_subdir \
// RUN:   --cuda-path=%S/Inputs/CUDA_111/usr/local/cuda \
// RUN:   -x cuda %s 2>&1 | FileCheck %s --check-prefix=CUDA
// CUDA: "-cc1" "-triple" "nvptx64-nvidia-cuda-llvm"
// CUDA-SAME: "-mlink-builtin-bitcode"
// CUDA-SAME: "{{.*}}resource_dir_with_per_target_subdir{{/|\\\\}}lib{{/|\\\\}}nvptx64-nvidia-cuda{{/|\\\\}}libclc.bc"

// RUN: %clang -### --target=x86_64-unknown-linux-gnu --offload-arch=sm_52 \
// RUN:   -foffload-via-llvm --no-offloadlib \
// RUN:   -resource-dir %S/Inputs/resource_dir_with_per_target_subdir \
// RUN:   --cuda-path=%S/Inputs/CUDA_111/usr/local/cuda \
// RUN:   -x cuda %s 2>&1 | FileCheck %s --check-prefix=CUDA-NO-OFFLOADLIB
// CUDA-NO-OFFLOADLIB: "-cc1" "-triple" "nvptx64-nvidia-cuda-llvm"
// CUDA-NO-OFFLOADLIB-NOT: "-mlink-builtin-bitcode"
// CUDA-NO-OFFLOADLIB-NOT: libclc.bc

void f(void) {}
