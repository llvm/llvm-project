// UNSUPPORTED: system-windows

// RUN: touch %t.o

// Test HIP runtime lib args specified by --rocm-path.
// RUN: %clang -### --hip-link --target=x86_64-unknown-freebsd \
// RUN:   --rocm-path=%S/Inputs/rocm %t.o 2>&1 \
// RUN:   | FileCheck %s

// Test HIP runtime lib is linked without --hip-link when there is HIP input file.
// RUN: %clang -### --target=x86_64-unknown-freebsd -nogpuinc \
// RUN:   --offload-arch=gfx908 --rocm-path=%S/Inputs/rocm %s 2>&1 \
// RUN:   | FileCheck %s

// CHECK: "{{.*/Inputs/rocm/lib/libamdhip64.so}}" "-L{{.*/Inputs/rocm/lib}}"
