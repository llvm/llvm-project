// REQUIRES: bpf-registered-target
// RUN: %clang_cc1 -triple bpfel -debug-info-kind=limited -emit-llvm-bc %s -o %t.default
// RUN: %clang_cc1 -triple bpfel -debug-info-kind=limited -emit-llvm-bc %s -DOTHER -gprune-btf -o %t.prune
// RUN: %clang_cc1 -triple bpfel -debug-info-kind=limited -emit-llvm-bc %s -DOTHER -gno-prune-btf -o %t.keep
// RUN: llvm-link %t.default %t.prune | llc -o - | FileCheck %s --check-prefix=PRUNE
// RUN: llvm-link %t.prune %t.default | llc -o - | FileCheck %s --check-prefix=PRUNE
// RUN: llvm-link %t.default %t.keep | llc -o - | FileCheck %s --check-prefix=KEEP

// Explicitly requesting the BPF default in another module must not change
// the pointer-only pointee into a full definition. Opting out must.
// PRUNE: BTF_KIND_STRUCT
// PRUNE: BTF_KIND_FWD
// KEEP-NOT: BTF_KIND_FWD
// KEEP-COUNT-2: BTF_KIND_STRUCT
// KEEP-NOT: BTF_KIND_FWD

#ifdef OTHER
int g(void) { return 1; }
#else
struct item { int x; };
struct wrapper { struct item *p; };
int f(struct wrapper *w) { return !!w->p; }
#endif
