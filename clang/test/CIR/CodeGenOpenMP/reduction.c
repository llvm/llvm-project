// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fclangir -emit-cir %s -o - \
// RUN:   | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM,LLVM-CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM,LLVM-OGCG

// Host reductions without `target`. Each built-in reduction identifier gets
// its own omp.declare_reduction, named after the operator and the item's CIR
// type, whose init region stores the identifier's identity value and whose
// combiner region computes `lhs = lhs op rhs`.
void parallel_for_ops(void) {
  int p = 1, mn = 0, mx = 0, l = 1, o = 0, x = 0;
  unsigned umn = 0, umx = 0;
#pragma omp parallel for reduction(*: p) reduction(min: mn, umn) \
    reduction(max: mx, umx) reduction(&&: l) reduction(||: o) reduction(^: x)
  for (int i = 0; i < 10; ++i) {
    p *= i;
    mn = i;
    umn = i;
    mx = i;
    umx = i;
    l = l && i;
    o = o || i;
    x ^= i;
  }
}

// CIR-LABEL: cir.func{{.*}}@parallel_for_ops(
// CIR: omp.wsloop private({{.*}}) reduction(byref @".omp.reduction.mul.byref.int<s, 32>" {{.*}}, byref @".omp.reduction.min.byref.int<s, 32>" {{.*}}, byref @".omp.reduction.min.byref.int<u, 32>" {{.*}}, byref @".omp.reduction.max.byref.int<s, 32>" {{.*}}, byref @".omp.reduction.max.byref.int<u, 32>" {{.*}}, byref @".omp.reduction.land.byref.int<s, 32>" {{.*}}, byref @".omp.reduction.lor.byref.int<s, 32>" {{.*}}, byref @".omp.reduction.xor.byref.int<s, 32>" {{.*}} : !cir.ptr<!s32i>, !cir.ptr<!s32i>, !cir.ptr<!u32i>, !cir.ptr<!s32i>, !cir.ptr<!u32i>, !cir.ptr<!s32i>, !cir.ptr<!s32i>, !cir.ptr<!s32i>) {

// CIR: omp.declare_reduction @".omp.reduction.mul.byref.int<s, 32>" byref_element_type(!s32i)
// CIR: } init {
// CIR: cir.const #cir.int<1> : !s32i
// CIR: } combiner {
// CIR: cir.mul nsw %{{.*}}, %{{.*}} : !s32i

// CIR: omp.declare_reduction @".omp.reduction.min.byref.int<s, 32>" byref_element_type(!s32i)
// CIR: } init {
// CIR: cir.const #cir.int<2147483647> : !s32i
// CIR: } combiner {
// CIR: cir.cmp lt %{{.*}}, %{{.*}} : !s32i

// CIR: omp.declare_reduction @".omp.reduction.min.byref.int<u, 32>" byref_element_type(!u32i)
// CIR: } init {
// CIR: cir.const #cir.int<4294967295> : !u32i
// CIR: } combiner {
// CIR: cir.cmp lt %{{.*}}, %{{.*}} : !u32i

// CIR: omp.declare_reduction @".omp.reduction.max.byref.int<s, 32>" byref_element_type(!s32i)
// CIR: } init {
// CIR: cir.const #cir.int<-2147483648> : !s32i
// CIR: } combiner {
// CIR: cir.cmp gt %{{.*}}, %{{.*}} : !s32i

// CIR: omp.declare_reduction @".omp.reduction.max.byref.int<u, 32>" byref_element_type(!u32i)
// CIR: } init {
// CIR: cir.const #cir.int<0> : !u32i
// CIR: } combiner {
// CIR: cir.cmp gt %{{.*}}, %{{.*}} : !u32i

// CIR: omp.declare_reduction @".omp.reduction.land.byref.int<s, 32>" byref_element_type(!s32i)
// CIR: } init {
// CIR: cir.const #cir.int<1> : !s32i
// CIR: } combiner {
// CIR: cir.cast int_to_bool
// CIR: cir.const #false

// CIR: omp.declare_reduction @".omp.reduction.lor.byref.int<s, 32>" byref_element_type(!s32i)
// CIR: } init {
// CIR: cir.const #cir.int<0> : !s32i
// CIR: } combiner {
// CIR: cir.cast int_to_bool
// CIR: cir.const #true

// CIR: omp.declare_reduction @".omp.reduction.xor.byref.int<s, 32>" byref_element_type(!s32i)
// CIR: } init {
// CIR: cir.const #cir.int<0> : !s32i
// CIR: } combiner {
// CIR: cir.xor %{{.*}}, %{{.*}} : !s32i

// Both paths combine the eight items in clause order after the runtime reduce
// call. CIR calls the blocking __kmpc_reduce, while OGCG calls
// __kmpc_reduce_nowait and also emits the runtime's atomic fallback, which
// CIR doesn't implement.
// LLVM-LABEL: define {{.*}} void @parallel_for_ops(
// LLVM-CIR:     call i32 @__kmpc_reduce(ptr @{{.*}}, i32 %{{.*}}, i32 8, i64 64,
// LLVM-OGCG:    call i32 @__kmpc_reduce_nowait(ptr @{{.*}}, i32 %{{.*}}, i32 8, i64 64,
// LLVM:         mul nsw i32
// LLVM:         icmp slt i32
// LLVM:         icmp ult i32
// LLVM:         icmp sgt i32
// LLVM:         icmp ugt i32
// LLVM:         xor i32
// LLVM-OGCG:    atomicrmw min ptr
// LLVM-OGCG:    atomicrmw umin ptr
// LLVM-OGCG:    atomicrmw max ptr
// LLVM-OGCG:    atomicrmw umax ptr
// LLVM-OGCG:    atomicrmw xor ptr

// Two items with the same operator and type share one omp.declare_reduction.
void same_op_and_type(void) {
  int a = 0, b = 0;
#pragma omp parallel for reduction(+: a, b)
  for (int i = 0; i < 10; ++i) {
    a += i;
    b += i;
  }
}

// CIR-LABEL: cir.func{{.*}}@same_op_and_type(
// CIR: omp.wsloop private({{.*}}) reduction(byref @".omp.reduction.add.byref.int<s, 32>" %{{.*}} -> %{{.*}}, byref @".omp.reduction.add.byref.int<s, 32>" %{{.*}} -> %{{.*}} : !cir.ptr<!s32i>, !cir.ptr<!s32i>) {
// CIR: omp.declare_reduction @".omp.reduction.add.byref.int<s, 32>"
// CIR-NOT: omp.declare_reduction @".omp.reduction.add.byref.int<s, 32>"
// CIR-LABEL: cir.func{{.*}}@teams_reduction(

// LLVM-LABEL: define {{.*}} void @same_op_and_type(
// LLVM-CIR:     call i32 @__kmpc_reduce(ptr @{{.*}}, i32 %{{.*}}, i32 2, i64 16,
// LLVM-OGCG:    call i32 @__kmpc_reduce_nowait(ptr @{{.*}}, i32 %{{.*}}, i32 2, i64 16,

// A standalone `teams` reduction reuses the declaration from above and
// combines the per-team copies once at the end of the teams region.
void teams_reduction(void) {
  int t = 0;
#pragma omp teams reduction(+: t)
  t += 1;
}

// CIR: omp.teams reduction(byref @".omp.reduction.add.byref.int<s, 32>" %{{.*}} -> %{{.*}} : !cir.ptr<!s32i>) {

// LLVM-LABEL: define {{.*}} void @teams_reduction(
// LLVM:         call void (ptr, i32, ptr, ...) @__kmpc_fork_teams(
// LLVM:         call i32 @__kmpc_reduce(ptr @{{.*}}, i32 %{{.*}}, i32 1, i64 8,

// `_Float16` and `__bf16` have the same width but get separate declarations.
void half_types(void) {
  _Float16 h = 0;
  __bf16 bh = 0;
#pragma omp parallel for reduction(+: h, bh)
  for (int i = 0; i < 10; ++i) {
    h += 1;
    bh += 1;
  }
}

// CIR-LABEL: cir.func{{.*}}@half_types(
// CIR: omp.wsloop private({{.*}}) reduction(byref @".omp.reduction.add.byref.f16" %{{.*}} -> %{{.*}}, byref @".omp.reduction.add.byref.bf16" %{{.*}} -> %{{.*}} : !cir.ptr<!cir.f16>, !cir.ptr<!cir.bf16>) {
// CIR: omp.declare_reduction @".omp.reduction.add.byref.f16" byref_element_type(!cir.f16)
// CIR: omp.declare_reduction @".omp.reduction.add.byref.bf16" byref_element_type(!cir.bf16)

// Both paths compute the half-precision sums in float.
// LLVM-LABEL: define {{.*}} void @half_types(
// LLVM:         fpext half
// LLVM:         fptrunc float {{.*}} to half
// LLVM:         fpext bfloat
// LLVM:         fptrunc float {{.*}} to bfloat

// A private copy aligned beyond its type's natural alignment can't reuse the
// plain `int` declaration from above, whose alloc region is only 4-aligned.
typedef int AlignedInt __attribute__((aligned(4096)));
void aligned_types(void) {
  AlignedInt t = 0;
  int v __attribute__((aligned(256))) = 0;
#pragma omp parallel for reduction(+: t, v)
  for (int i = 0; i < 10; ++i) {
    t += i;
    v += i;
  }
}

// CIR-LABEL: cir.func{{.*}}@aligned_types(
// CIR: omp.wsloop private({{.*}}) reduction(byref @".omp.reduction.add.byref.int<s, 32>.align4096" %{{.*}} -> %{{.*}}, byref @".omp.reduction.add.byref.int<s, 32>.align256" %{{.*}} -> %{{.*}} : !cir.ptr<!s32i>, !cir.ptr<!s32i>) {
// CIR: omp.declare_reduction @".omp.reduction.add.byref.int<s, 32>.align4096" byref_element_type(!s32i) : !cir.ptr<!s32i> alloc {
// CIR-NEXT: cir.alloca "t" align(4096)
// CIR: omp.declare_reduction @".omp.reduction.add.byref.int<s, 32>.align256" byref_element_type(!s32i) : !cir.ptr<!s32i> alloc {
// CIR-NEXT: cir.alloca "v" align(256)

// The private copies in the outlined parallel body keep the alignment.
// LLVM-LABEL: define {{.*}} void @aligned_types(
// LLVM-CIR:     define internal void @aligned_types..omp_par(
// LLVM-OGCG:    define internal void @aligned_types.omp_outlined(
// LLVM:           alloca i32, align 4096
// LLVM:           alloca i32, align 256
