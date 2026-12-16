// Tests that the SYCL toolchain links libclang_rt.builtins.bc for spirv64
// via -mlink-builtin-bitcode when it is present, that a missing library is
// skipped without a diagnostic, that --no-offloadlib suppresses it, and that
// -nolibsycl does not suppress it (builtins are target infrastructure, not
// SYCL runtime).

// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   -resource-dir=%S/Inputs/spirv64-sycl %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-BUILTIN-BC
// CHECK-BUILTIN-BC: "-triple" "spirv64-unknown-unknown"
// CHECK-BUILTIN-BC: "-mlink-builtin-bitcode" "{{.*}}lib{{[/\\]+}}spirv64-unknown-unknown{{[/\\]+}}libclang_rt.builtins.bc"

// A short --offload-targets= spelling finds the same per-target directory.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   --offload-targets=spirv64 -resource-dir=%S/Inputs/spirv64-sycl %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-SHORT-TRIPLE
// CHECK-SHORT-TRIPLE: "-triple" "spirv64"
// CHECK-SHORT-TRIPLE: "-mlink-builtin-bitcode" "{{.*}}lib{{[/\\]+}}spirv64-unknown-unknown{{[/\\]+}}libclang_rt.builtins.bc"

// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r --no-offloadlib \
// RUN:   -resource-dir=%S/Inputs/spirv64-sycl %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-NO-OFFLOADLIB
// CHECK-NO-OFFLOADLIB: "-cc1" "-triple" "spirv64-unknown-unknown"
// CHECK-NO-OFFLOADLIB-NOT: "-mlink-builtin-bitcode"

// -nolibsycl suppresses the SYCL runtime library but NOT compiler-rt builtins.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -nolibsycl \
// RUN:   -resource-dir=%S/Inputs/spirv64-sycl %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-NOLIBSYCL
// CHECK-NOLIBSYCL: "-triple" "spirv64-unknown-unknown"
// CHECK-NOLIBSYCL: "-mlink-builtin-bitcode" "{{.*}}lib{{[/\\]+}}spirv64-unknown-unknown{{[/\\]+}}libclang_rt.builtins.bc"

// Test the flat layout used with LLVM_ENABLE_PER_TARGET_RUNTIME_DIR=OFF:
// lib/<os>/libclang_rt.builtins-spirv64.bc
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   -resource-dir=%S/Inputs/spirv64-sycl-flat-layout %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-FLAT-LAYOUT-BC
// CHECK-FLAT-LAYOUT-BC: "-triple" "spirv64-unknown-unknown"
// CHECK-FLAT-LAYOUT-BC: "-mlink-builtin-bitcode" "{{.*}}lib{{[/\\]+}}linux{{[/\\]+}}libclang_rt.builtins-spirv64.bc"

// A missing library is skipped without a diagnostic.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r \
// RUN:   -resource-dir=%t/nonexistent %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-MISSING
// CHECK-MISSING-NOT: error:
// CHECK-MISSING: "-cc1" "-triple" "spirv64-unknown-unknown"
// CHECK-MISSING-NOT: "-mlink-builtin-bitcode"

// Compilations that stop at or before the compile phase produce no device LLVM
// IR module, so the library is not linked even when it is present.
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -E \
// RUN:   -resource-dir=%S/Inputs/spirv64-sycl %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-NO-CODEGEN
// RUN: %clang -### --target=x86_64-unknown-linux-gnu -fsycl --offload-arch=igca_30r -fsyntax-only \
// RUN:   -resource-dir=%S/Inputs/spirv64-sycl %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=CHECK-NO-CODEGEN
// CHECK-NO-CODEGEN: "-triple" "spirv64-unknown-unknown"
// CHECK-NO-CODEGEN-NOT: "-mlink-builtin-bitcode"
