// Needs chmod
// UNSUPPORTED: system-windows
// On macOS CI, running the fake offload-arch can take longer than
// CLANG_TOOLCHAIN_PROGRAM_TIMEOUT, see
// https://github.com/llvm/llvm-project/issues/238903.
// UNSUPPORTED: system-darwin
// XFAIL: target={{.*}}-zos{{.*}}

// RUN: mkdir -p %t
// RUN: cp %S/Inputs/offload-arch/offload_arch_sm_70_gfx906_gfx90a_xe_pvc %t/
// RUN: cp %S/Inputs/offload-arch/offload_arch_sm_70_gfx90a %t/
// RUN: chmod +x %t/offload_arch_sm_70_gfx906_gfx90a_xe_pvc
// RUN: chmod +x %t/offload_arch_sm_70_gfx90a

/// For SYCL offloading, --offload-arch=native asks offload-arch for Intel GPUs
/// only.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-arch=native --offload-arch-tool=%t/offload_arch_sm_70_gfx906_gfx90a_xe_pvc \
// RUN:   -c %s 2>&1 | FileCheck %s
// CHECK-NOT: "device-sycl ({{amdgpu|nvptx}}
// CHECK: offload, "device-sycl (spirv64-unknown-unknown:igca_20ca)"
// CHECK-NOT: "device-sycl ({{amdgpu|nvptx}}

/// Without an Intel GPU, SYCL reports that no GPU was found, as HIP and CUDA
/// do.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-arch=native --offload-arch-tool=%t/offload_arch_sm_70_gfx90a \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=NO-GPU %s
// NO-GPU: error: cannot determine sycl architecture: No GPU detected in the system

/// For SYCL with an explicit SPIR-V target, --offload-arch=native also asks
/// offload-arch for Intel GPUs only.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=native \
// RUN:   --offload-arch-tool=%t/offload_arch_sm_70_gfx906_gfx90a_xe_pvc \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=TARGET %s

/// For SYCL with an explicit SPIR-V target, -foffload-via-llvm still lists
/// only Intel GPUs.
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=native \
// RUN:   -foffload-via-llvm \
// RUN:   --offload-arch-tool=%t/offload_arch_sm_70_gfx906_gfx90a_xe_pvc \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=TARGET %s

/// Only the Intel GPU (igca_20ca) gets a device compilation.
// TARGET:      +- 0: input, "{{.*}}sycl-system-arch.cpp", c++, (host-sycl)
// TARGET-NEXT: +- 1: preprocessor, {0}, c++-cpp-output, (host-sycl)
// TARGET-NEXT: +- 2: compiler, {1}, ir, (host-sycl)
// TARGET-NEXT: |              +- 3: input, "{{.*}}sycl-system-arch.cpp", c++, (device-sycl, igca_20ca)
// TARGET-NEXT: |           +- 4: preprocessor, {3}, c++-cpp-output, (device-sycl, igca_20ca)
// TARGET-NEXT: |        +- 5: compiler, {4}, ir, (device-sycl, igca_20ca)
// TARGET-NEXT: |     +- 6: backend, {5}, ir, (device-sycl, igca_20ca)
// TARGET-NEXT: |  +- 7: offload, "device-sycl (spirv64-unknown-unknown:igca_20ca)" {6}, ir
// TARGET-NEXT: |- 8: llvm-offload-binary, {7}, image, (device-sycl)
// TARGET-NEXT: +- 9: offload, "host-sycl (x86_64-unknown-linux-gnu)" {2}, "device-sycl (x86_64-unknown-linux-gnu)" {8}, ir
// TARGET-NEXT: +- 10: backend, {9}, assembler, (host-sycl)
// TARGET-NEXT: 11: assembler, {10}, object, (host-sycl)
// The previous line is final, nothing else after it
// TARGET-NOT: {{.+}}

/// Without an Intel GPU, the error names the SPIR-V target, as the errors for
/// NVPTX and AMDGPU targets name theirs.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=native \
// RUN:   --offload-arch-tool=%t/offload_arch_sm_70_gfx90a \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=NO-INTEL-GPU %s
// NO-INTEL-GPU: error: cannot determine spirv64 architecture: No Intel GPU detected in the system

/// --offload-arch=native is replaced by the detected GPU names, which are then
/// checked like names given directly. An Intel GPU name needs a plain SPIR-V
/// target, so the detected xe-pvc is rejected for spirv64-intel.
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-intel --offload-arch=native \
// RUN:   --offload-arch-tool=%t/offload_arch_sm_70_gfx906_gfx90a_xe_pvc \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=INTEL-TRIPLE %s
// INTEL-TRIPLE: error: the target architecture 'xe-pvc' is not supported by the target 'spirv64-intel'
