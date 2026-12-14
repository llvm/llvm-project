// Needs chmod
// UNSUPPORTED: system-windows
// XFAIL: target={{.*}}-zos{{.*}}

// RUN: mkdir -p %t
// RUN: cp %S/Inputs/offload-arch/offload_arch_sm_70_xe_pvc_by_vendor %t/
// RUN: chmod +x %t/offload_arch_sm_70_xe_pvc_by_vendor

/// With a SPIR-V target, --offload-arch=native asks offload-arch for the
/// system's Intel GPUs only and builds for their IGCA target (xe-pvc is in
/// igca_20ca).
// RUN: %clang -ccc-print-phases --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=native \
// RUN:   --offload-arch-tool=%t/offload_arch_sm_70_xe_pvc_by_vendor -c %s 2>&1 \
// RUN:   | FileCheck %s --implicit-check-not=sm_70
// CHECK: offload, "device-sycl (spirv64-unknown-unknown:igca_20ca)"
