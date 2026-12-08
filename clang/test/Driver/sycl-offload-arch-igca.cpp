/// Tests for Intel IGCA targets in --offload-arch.

// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=igca_20ca \
// RUN:   -c %s 2>&1 | FileCheck %s
/// The IGCA target is the target CPU of the device compilation, so that the
/// IGCA macros are defined for device code:
// CHECK: "-cc1" "-triple" "spirv64-unknown-unknown"{{.*}} "-fsycl-is-device"{{.*}} "-target-cpu" "igca_20ca"
// CHECK: llvm-offload-binary{{.*}} "--image=file={{.*}}.bc,triple=spirv64-unknown-unknown,arch=igca_20ca,kind=sycl"

/// "generic" is not an IGCA target, so the device compilation gets no target CPU:
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=generic \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=CHK-GENERIC %s
// CHK-GENERIC-NOT: "-target-cpu" "generic"
// CHK-GENERIC: "-cc1" "-triple" "spirv64-unknown-unknown"{{.*}} "-fsycl-is-device"
// CHK-GENERIC-NOT: "-target-cpu" "generic"

/// Reject IGCA targets that no device can run:
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=igca_42a \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=CHK-INVALID %s
// CHK-INVALID: error: unsupported IGCA gpu architecture: igca_42a
// CHK-INVALID-NOT: llvm-offload-binary

/// IGCA targets should not accept feature suffixes, so a valid target followed
/// by a feature suffix should be rejected:
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-unknown --offload-arch=igca_20ca:foo \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=CHK-FEATURE %s
// CHK-FEATURE: error: unsupported IGCA gpu architecture: igca_20ca:foo
// CHK-FEATURE-NOT: llvm-offload-binary

/// A valid IGCA target is still rejected on NVPTX and AMDGPU device triples.
/// SYCL rejects an NVIDIA target itself, and AMDGPU uses the existing HIP
/// diagnostic:
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=nvptx64-nvidia-cuda --offload-arch=igca_20ca \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=CHK-NVPTX %s
// CHK-NVPTX: error: invalid or unsupported offload target: 'nvptx64-nvidia-cuda'
// CHK-NVPTX-NOT: llvm-offload-binary

// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=amdgcn-amd-amdhsa --offload-arch=igca_20ca \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=CHK-AMDGPU %s
// CHK-AMDGPU: error: unsupported HIP gpu architecture: igca_20ca
// CHK-AMDGPU-NOT: llvm-offload-binary

/// A valid IGCA target, like an Intel GPU name, needs a plain SPIR-V target:
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-amd-amdhsa --offload-arch=igca_20ca \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=CHK-NOT-PLAIN -DTRIPLE=spirv64-amd-amdhsa %s
// RUN: not %clang -### --target=x86_64-unknown-linux-gnu -fsycl \
// RUN:   --offload-targets=spirv64-unknown-amdhsa --offload-arch=igca_20ca \
// RUN:   -c %s 2>&1 | FileCheck -check-prefix=CHK-NOT-PLAIN -DTRIPLE=spirv64-unknown-amdhsa %s
// CHK-NOT-PLAIN: error: the target architecture 'igca_20ca' is not supported by the target '[[TRIPLE]]'
// CHK-NOT-PLAIN-NOT: llvm-offload-binary
