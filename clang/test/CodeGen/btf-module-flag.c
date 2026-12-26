// Verify that -gbtf and -gprune-btf/-gno-prune-btf set the expected module
// flags in LLVM IR.
//
// RUN: %clang_cc1 -triple x86_64-linux-gnu -gbtf -debug-info-kind=limited -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=BTF
// RUN: %clang_cc1 -triple x86_64-linux-gnu -gbtf -gprune-btf -debug-info-kind=limited -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=BTF-PRUNE
// RUN: %clang_cc1 -triple x86_64-linux-gnu -gbtf -gno-prune-btf -gprune-btf \
// RUN:   -debug-info-kind=limited -emit-llvm -o - %s | FileCheck %s --check-prefix=BTF-PRUNE
// RUN: %clang_cc1 -triple x86_64-linux-gnu -gbtf -gprune-btf -gno-prune-btf \
// RUN:   -debug-info-kind=limited -emit-llvm -o - %s | FileCheck %s --check-prefix=BTF
// RUN: %clang_cc1 -triple x86_64-linux-gnu -gbtf -gno-prune-btf -debug-info-kind=limited -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=BTF
// RUN: %clang_cc1 -triple bpfel -gbtf -gno-prune-btf -debug-info-kind=limited -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=BTF-NOPRUNE
// RUN: %clang_cc1 -triple x86_64-linux-gnu -debug-info-kind=limited -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=NO-BTF

// BTF-DAG: !{i32 7, !"BTF", i32 1}
// BTF-NOT: !"BTF Prune"
// BTF-NOT: !"Dwarf Version"
// BTF-PRUNE-DAG: !{i32 7, !"BTF", i32 1}
// BTF-PRUNE-DAG: !{i32 8, !"BTF Prune", i32 1}
// BTF-NOPRUNE-DAG: !{i32 7, !"BTF", i32 1}
// BTF-NOPRUNE-DAG: !{i32 8, !"BTF Prune", i32 0}
// NO-BTF-NOT: !"BTF"

int main(void) { return 0; }
