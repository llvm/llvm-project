// REQUIRES: amdgpu-registered-target, x86-registered-target

// RUN: split-file %s %t
// RUN: %clang -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpulib %t/kernel.hip
// RUN: %clang -### -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpulib %t/kernel.hip 2>&1 | FileCheck %s
// RUN: %clang -### -fsyntax-only --target=x86_64-unknown-linux-gnu --rocm-path=%t/sdk -nogpuinc -nogpulib %t/kernel.hip 2>&1 | FileCheck %s --check-prefix=NO-HIPCCL --implicit-check-not='"-idirafter" "{{[^"]*[/\\]+hipccl}}"'

// RUN: %clang -fsyntax-only --target=x86_64-unknown-linux-gnu \
// RUN:   --rocm-path=%t/sdk -nogpulib --hipstdpar \
// RUN:   --hipstdpar-path=%t/hipstdpar --hipstdpar-thrust-path=%t/hipstdpar \
// RUN:   --hipstdpar-prim-path=%t/hipstdpar -DEXPECTED_THRUST=2 %t/hipstdpar.cpp

// NOTE: Do not autogenerate. These checks verify hipccl is added to the
// SDK search paths. The base ROCm include path is added later as
// -internal-isystem by the late hook (tested in hip-include-path.hip).
// CHECK-COUNT-2: "-idirafter" "{{[^"]*[/\\]+sdk[/\\]+include[/\\]+}}hipccl"
// NO-HIPCCL-COUNT-2: "-cc1"

//--- kernel.hip
#include <cuda/std/atomic>
#include <thrust/version.h>

#ifndef EXPECTED_THRUST
#define EXPECTED_THRUST 1
#endif

static_assert(HIPCCL_ATOMIC == 1 && HIPCCL_THRUST == EXPECTED_THRUST);

//--- hipstdpar.cpp
#include "kernel.hip"

//--- sdk/include/hipccl/cuda/std/atomic
#include <cuda/std/detail/__config>

//--- sdk/include/hipccl/cuda/std/detail/__config
#define HIPCCL_ATOMIC 1

//--- sdk/include/hipccl/thrust/version.h
#define HIPCCL_THRUST 1

//--- hipstdpar/hipstdpar_lib.hpp
// Mock HIPStdPar forwarding header.

//--- hipstdpar/thrust/version.h
#define HIPCCL_THRUST 2

//--- hipstdpar/rocprim/rocprim.hpp
// Mock rocPRIM header.
