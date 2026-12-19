// REQUIRES: x86-registered-target, amdgpu-registered-target

// RUN: not %clang -### --target=x86_64-unknown-linux-gnu \
// RUN:   --hipstdpar --hipstdpar-path=/does/not/exist -nogpulib    \
// RUN:   -nogpuinc --compile %s 2>&1 | \
// RUN:   FileCheck --check-prefix=HIPSTDPAR-MISSING-LIB %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu \
// RUN:   --hipstdpar --hipstdpar-path=%S/Inputs/hipstdpar             \
// RUN:   --hipstdpar-thrust-path=%S/Inputs/hipstdpar/thrust \
// RUN:   --hipstdpar-prim-path=%S/Inputs/hipstdpar/rocprim \
// RUN:   -nogpulib -nogpuinc --compile %s 2>&1 | \
// RUN:   FileCheck --check-prefix=HIPSTDPAR-COMPILE %s
// RUN: touch %t.o
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --hipstdpar %t.o 2>&1 | FileCheck --check-prefix=HIPSTDPAR-LINK %s

// HIPSTDPAR-MISSING-LIB: error: cannot find HIP Standard Parallelism Acceleration library; provide it via '--hipstdpar-path'
// HIPSTDPAR-COMPILE: "-x" "hip"
// HIPSTDPAR-COMPILE: "-idirafter" "{{.*/thrust}}"
// HIPSTDPAR-COMPILE: "-idirafter" "{{.*/rocprim}}"
// HIPSTDPAR-COMPILE: "-idirafter" "{{.*/Inputs/hipstdpar}}"
// HIPSTDPAR-COMPILE: "-include" "hipstdpar_lib.hpp"
// HIPSTDPAR-LINK: "-rpath"
// HIPSTDPAR-LINK: "{{.*hip.*}}"

// Check that --hipstdpar is forwarded to the linker wrapper as a device
// compiler arg when using the new offloading driver.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu \
// RUN:   --hipstdpar --hipstdpar-path=%S/Inputs/hipstdpar \
// RUN:   --hipstdpar-thrust-path=%S/Inputs/hipstdpar/thrust \
// RUN:   --hipstdpar-prim-path=%S/Inputs/hipstdpar/rocprim \
// RUN:   -nogpulib -nogpuinc -c %s 2>&1 | \
// RUN:   FileCheck --check-prefix=HIPSTDPAR-NEW-DRV %s
// HIPSTDPAR-NEW-DRV: {{".*clang-linker-wrapper"}}
// HIPSTDPAR-NEW-DRV-SAME: "--device-compiler=spirv64-amd-amdhsa=--hipstdpar"

// Check that the base AMDGPU toolchain translates --hipstdpar to the backend
// flag. This is the path taken by the inner clang invocation from the linker
// wrapper (clang --target=amdgcn-amd-amdhsa --hipstdpar ...).
// RUN: %clang -### --target=amdgcn-amd-amdhsa \
// RUN:   --hipstdpar --hipstdpar-path=%S/Inputs/hipstdpar \
// RUN:   --hipstdpar-thrust-path=%S/Inputs/hipstdpar/thrust \
// RUN:   --hipstdpar-prim-path=%S/Inputs/hipstdpar/rocprim \
// RUN:   --rocm-path=%S/Inputs/rocm -nogpulib %s 2>&1 | \
// RUN:   FileCheck --check-prefix=HIPSTDPAR-AMDGPU-TC %s
// HIPSTDPAR-AMDGPU-TC: "-mllvm" "-amdgpu-enable-hipstdpar"

// Check that the base AMDGPU toolchain linker forwards the hipstdpar flag as a
// plugin-opt for the LTO path.
// RUN: %clang -### --target=amdgcn-amd-amdhsa \
// RUN:   --hipstdpar -flto --hipstdpar-path=%S/Inputs/hipstdpar \
// RUN:   --hipstdpar-thrust-path=%S/Inputs/hipstdpar/thrust \
// RUN:   --hipstdpar-prim-path=%S/Inputs/hipstdpar/rocprim \
// RUN:   --rocm-path=%S/Inputs/rocm -nogpulib %s 2>&1 | \
// RUN:   FileCheck --check-prefix=HIPSTDPAR-AMDGPU-LTO %s
// HIPSTDPAR-AMDGPU-LTO: {{.*}}ld.lld
// HIPSTDPAR-AMDGPU-LTO-SAME: "-plugin-opt=-amdgpu-enable-hipstdpar"

// Check that without --hipstdpar none of the backend flags are added.
// RUN: %clang -### --target=amdgcn-amd-amdhsa \
// RUN:   -flto -nogpulib %s 2>&1 | \
// RUN:   FileCheck --check-prefix=NO-HIPSTDPAR %s
// NO-HIPSTDPAR-NOT: "-amdgpu-enable-hipstdpar"

// NOTE: Do not autogenerate. These checks constrain the order of selected
// include arguments in the printed driver job.
// Check that hipccl defaults come before legacy defaults and that explicit
// component paths take precedence over both. The legacy forwarding header
// remains a fallback when the Thrust path is overridden.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --hipstdpar --rocm-path=%S/Inputs/rocm -nogpulib --compile %s 2>&1 | FileCheck --check-prefix=HIPSTDPAR-HIPCCL %s
// RUN: %clang -### --target=x86_64-unknown-linux-gnu --hipstdpar \
// RUN:   --rocm-path=%S/Inputs/rocm --hipstdpar-thrust-path=%S/Inputs/hipstdpar/thrust \
// RUN:   --hipstdpar-prim-path=%S/Inputs/hipstdpar/rocprim -nogpulib --compile %s 2>&1 | \
// RUN:   FileCheck --check-prefixes=HIPSTDPAR-HIPCCL,HIPSTDPAR-OVERRIDES %s
// HIPSTDPAR-HIPCCL: "-cc1"
// HIPSTDPAR-OVERRIDES-SAME: "-idirafter" "{{[^"]*Inputs[/\\]+hipstdpar[/\\]+thrust}}" "-idirafter" "{{[^"]*Inputs[/\\]+hipstdpar[/\\]+rocprim}}"
// HIPSTDPAR-HIPCCL-SAME: "-idirafter" "[[INC:[^"]*Inputs[/\\]+rocm[/\\]+include]]{{/|\\\\}}hipccl"
// HIPSTDPAR-HIPCCL-SAME: "-idirafter" "[[INC]]{{/|\\\\}}hipccl/thrust/system/hip/hipstdpar"
// HIPSTDPAR-HIPCCL-SAME: "-idirafter" "[[INC]]/thrust/system/hip/hipstdpar"
// HIPSTDPAR-HIPCCL-SAME: "-include" "hipstdpar_lib.hpp"
// The ROCm toolkit include path is added by AddHIPIncludeArgsLate after C++
// stdlib but before system headers.
// HIPSTDPAR-HIPCCL-SAME: "-internal-isystem" "[[INC]]"

// A Thrust override can coexist with rocPRIM in hipccl and a legacy forwarder.
// RUN: rm -rf %t.sdk
// RUN: mkdir -p %t.sdk/include/hipccl/thrust %t.sdk/include/hipccl/rocprim %t.sdk/include/thrust/system/hip/hipstdpar
// RUN: echo legacy_forwarder_selected > %t.sdk/include/thrust/system/hip/hipstdpar/hipstdpar_lib.hpp
// RUN: %clang --target=x86_64-unknown-linux-gnu --hipstdpar --offload-host-only \
// RUN:   --rocm-path=%t.sdk --hipstdpar-thrust-path=%S/Inputs/hipstdpar/thrust \
// RUN:   -E %s | FileCheck %s --check-prefix=LEGACY-FORWARDER
// LEGACY-FORWARDER: {{^}}legacy_forwarder_selected{{$}}
