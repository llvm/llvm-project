// UNSUPPORTED: system-windows

// RUN: touch %t.o

// RUN: %clang -### --hip-link --target=x86_64-linux-gnu \
// RUN:   --rocm-path=%S/Inputs/rocm-multiarch %t.o 2>&1 \
// RUN:   | FileCheck -check-prefixes=MULTIARCH %s

// MULTIARCH: "{{.*/Inputs/rocm-multiarch/lib/x86_64-linux-gnu/libamdhip64.so}}"
// MULTIARCH: "-L{{.*/Inputs/rocm-multiarch/lib/x86_64-linux-gnu}}"

// RUN: %clang -### --hip-link --target=x86_64-linux-gnu -frtlib-add-rpath \
// RUN:   --rocm-path=%S/Inputs/rocm-multiarch %t.o 2>&1 \
// RUN:   | FileCheck -check-prefixes=MULTIARCH-RPATH %s

// MULTIARCH-RPATH: "-rpath" "{{.*/Inputs/rocm-multiarch/lib/x86_64-linux-gnu}}"
// MULTIARCH-RPATH-SAME: "{{.*/Inputs/rocm-multiarch/lib/x86_64-linux-gnu/libamdhip64.so}}"

// RUN: %clang -### --hip-link --target=x86_64-linux-gnu \
// RUN:   --rocm-path=%S/Inputs/rocm %t.o 2>&1 \
// RUN:   | FileCheck -check-prefixes=FLAT %s

// FLAT: "{{.*/Inputs/rocm/lib/libamdhip64.so}}"
// FLAT-NOT: "{{.*/Inputs/rocm/lib/x86_64-linux-gnu/libamdhip64.so}}"
