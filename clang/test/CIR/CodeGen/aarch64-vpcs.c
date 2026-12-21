// RUN: %clang_cc1 -triple aarch64-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple aarch64-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple aarch64-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

typedef float v4f32 __attribute__((vector_size(16)));

struct pair {
  v4f32 a;
  v4f32 b;
};

void __attribute__((aarch64_vector_pcs)) decl_fn(int *);
struct pair __attribute__((aarch64_vector_pcs)) pair_fn(struct pair p);

// CIR-LABEL: cir.func {{.*}}@call_direct(
// CIR:         cir.call @decl_fn(%{{.*}}) cc(aarch64_vector_pcs)
// LLVM-LABEL: define dso_local void @call_direct(
// LLVM:         call aarch64_vector_pcs void @decl_fn(ptr noundef %{{.*}})
void call_direct(int *a) {
  decl_fn(a);
}

// CIR: cir.func private @decl_fn({{.*}}) cc(aarch64_vector_pcs)
// LLVM: declare aarch64_vector_pcs void @decl_fn(ptr noundef)

// CIR-LABEL: cir.func {{.*}}@def_fn({{.*}}) cc(aarch64_vector_pcs)
// CIR:         cir.call @decl_fn(%{{.*}}) cc(aarch64_vector_pcs)
// LLVM-LABEL: define dso_local aarch64_vector_pcs void @def_fn(
// LLVM:         call aarch64_vector_pcs void @decl_fn(ptr noundef %{{.*}})
void __attribute__((aarch64_vector_pcs)) def_fn(int *a) {
  decl_fn(a);
}

// CIR-LABEL: cir.func {{.*}}@call_indirect(
// CIR:         cir.call %{{.*}}(%{{.*}}) cc(aarch64_vector_pcs)
// LLVM-LABEL: define dso_local void @call_indirect(
// LLVM:         call aarch64_vector_pcs void %{{.*}}(ptr noundef %{{.*}})
void call_indirect(void (__attribute__((aarch64_vector_pcs)) *fp)(int *),
                   int *a) {
  fp(a);
}

// CIR-LABEL: cir.func {{.*}}@def_pair({{.*}}) -> !rec_pair cc(aarch64_vector_pcs)
// CIR:         cir.call @pair_fn(%{{.*}}) cc(aarch64_vector_pcs)
// LLVM-LABEL: define dso_local aarch64_vector_pcs %struct.pair @def_pair([2 x <4 x float>] alignstack(16) %{{.*}})
// LLVM:         call aarch64_vector_pcs %struct.pair @pair_fn([2 x <4 x float>] alignstack(16) %{{.*}})
struct pair __attribute__((aarch64_vector_pcs)) def_pair(struct pair p) {
  return pair_fn(p);
}

// CIR: cir.func private @pair_fn({{.*}}) -> !rec_pair cc(aarch64_vector_pcs)
// LLVM: declare aarch64_vector_pcs %struct.pair @pair_fn([2 x <4 x float>] alignstack(16))

struct incomplete;
struct incomplete __attribute__((aarch64_vector_pcs))
incomplete_fn(struct incomplete);

// CIR-LABEL: cir.func {{.*}}@address_of_incomplete_fn(
// CIR:         cir.get_global @incomplete_fn
// LLVM-LABEL: define dso_local ptr @address_of_incomplete_fn(
// LLVM:         ret ptr @incomplete_fn
void *address_of_incomplete_fn(void) { return (void *)incomplete_fn; }

// CIR: cir.func private @incomplete_fn(!rec_incomplete) -> !rec_incomplete cc(aarch64_vector_pcs)
