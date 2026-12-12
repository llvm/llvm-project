// Check SPIR-V support for LTO
// RUN: mkdir -p %t
// RUN: touch %t/a.c
// RUN: touch %t/b.c
// RUN: touch %t/a.o
// RUN: touch %t/b.o

// RUN: %clang -### --target=spirv64 -flto %t/a.c %t/b.c  -Xlinker --disable-verify 2>&1 | FileCheck --check-prefix=CHECK-POSITIVE-TOOL %s
// RUN: %clang -ccc-print-phases --target=spirv64 -flto %t/a.c %t/b.c 2>&1 | FileCheck --check-prefix=CHECK-POSITIVE-PHASES %s
// RUN: not %clang -### --target=spirv64 -flto %t/a.c %t/b.c --sycl-link 2>&1 | FileCheck --check-prefix=CHECK-ERROR %s

// RUN: %clang -### --target=spirv64 -flto %t/a.o %t/b.o  -Xlinker --disable-verify 2>&1 | FileCheck --check-prefix=CHECK-POSITIVE-TOOL-OBJ %s
// RUN: %clang -ccc-print-phases --target=spirv64 -flto %t/a.o %t/b.o 2>&1 | FileCheck --check-prefix=CHECK-POSITIVE-PHASES-OBJ %s
// RUN: not %clang -### --target=spirv64 -flto %t/a.o %t/b.o --sycl-link 2>&1 | FileCheck --check-prefix=CHECK-ERROR %s

// The optimization options are passed to llvm-lto.
// RUN: %clang -### --target=spirv64 -flto -O1 %t/a.o %t/b.o 2>&1 | FileCheck --check-prefix=CHECK-OPTIONS %s
// CHECK-OPTIONS: llvm-lto{{(.exe)?}}" "-O1" "{{[^"]*}}a.o" "{{[^"]*}}b.o" "-o" "a.out" "-enable-lto-internalization=false"
// RUN: %clang -### --target=spirv64 -flto -O2 -fno-vectorize -fno-slp-vectorize %t/a.o %t/b.o 2>&1 | FileCheck --check-prefix=CHECK-VECTORIZE %s
// CHECK-VECTORIZE: llvm-lto{{(.exe)?}}" "-O2" "-vectorize-loops=0" "-vectorize-slp=0" "{{[^"]*}}a.o"

// Linker options come after the optimization options, so they override them.
// RUN: %clang -### --target=spirv64 -flto -O2 -Wl,-O0 %t/a.o %t/b.o 2>&1 | FileCheck --check-prefix=CHECK-LINKER-OPT %s
// CHECK-LINKER-OPT: llvm-lto{{(.exe)?}}" "-O2" "-O0" "{{[^"]*}}a.o"

// CHECK-POSITIVE-TOOL: llvm-lto{{.*}} "{{.*}}a-{{.*}}.o" "{{.*}}b-{{.*}}.o" "--disable-verify" "-o" "a.out" "-enable-lto-internalization=false"

// CHECK-POSITIVE-PHASES: 0: input, "{{.*}}a.c", c
// CHECK-POSITIVE-PHASES: 1: preprocessor, {0}, cpp-output
// CHECK-POSITIVE-PHASES: 2: compiler, {1}, ir
// CHECK-POSITIVE-PHASES: 3: backend, {2}, lto-bc
// CHECK-POSITIVE-PHASES: 4: input, "{{.*}}b.c", c
// CHECK-POSITIVE-PHASES: 5: preprocessor, {4}, cpp-output
// CHECK-POSITIVE-PHASES: 6: compiler, {5}, ir
// CHECK-POSITIVE-PHASES: 7: backend, {6}, lto-bc
// CHECK-POSITIVE-PHASES: 8: linker, {3, 7}, image

// CHECK-POSITIVE-TOOL-OBJ:  llvm-lto{{.*}} "{{.*}}a.o" "{{.*}}b.o" "--disable-verify" "-o" "a.out" "-enable-lto-internalization=false"

// CHECK-POSITIVE-PHASES-OBJ: 0: input, "{{.*}}a.o", object
// CHECK-POSITIVE-PHASES-OBJ: 1: input, "{{.*}}b.o", object
// CHECK-POSITIVE-PHASES-OBJ: 2: linker, {0, 1}, image

// CHECK-ERROR: 'spirv64': unable to pass LLVM bit-code files to linker

