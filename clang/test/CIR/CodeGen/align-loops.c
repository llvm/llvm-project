// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s -check-prefix=CIR-NONE
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s -check-prefix=LLVM-NONE
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s -check-prefix=LLVM-NONE

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -falign-loops=8 -fclangir -emit-cir %s -o - | FileCheck %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -falign-loops=8 -fclangir -emit-llvm %s -o - | FileCheck %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -falign-loops=8 -emit-llvm %s -o - | FileCheck %s -check-prefix=LLVM

// -falign-loops=N is TU-wide and lives in #cir.lowering_options. LowerToLLVM
// adds "align-loops" to every function definition that is not marked
// runtime_func.

int decl(int);

int def(int x) { return decl(x); }

// CIR-NONE: cir.lowering_options = #cir.lowering_options<
// CIR-NONE-NOT: loop_alignment

// CIR: cir.lowering_options = #cir.lowering_options<{{.*}}loop_alignment = 8>

// LLVM-NONE-NOT: "align-loops"

// LLVM: define{{.*}} i32 @def(i32 {{.*}}) #[[DEF_ATTR:[0-9]+]]
// LLVM: declare{{.*}} i32 @decl(i32 {{.*}}) #[[DECL_ATTR:[0-9]+]]
// LLVM: attributes #[[DEF_ATTR]] = { {{.*}}"align-loops"="8"
// LLVM: attributes #[[DECL_ATTR]] = {
// LLVM-NOT: "align-loops"
// LLVM-SAME: }
