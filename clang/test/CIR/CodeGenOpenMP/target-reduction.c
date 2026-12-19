// REQUIRES: amdgpu-registered-target

// Host compilation (x86 host, AMDGPU offload target).
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-cir -fclangir %s -o - \
// RUN:   | FileCheck %s --check-prefix=CIR-HOST

// Device compilation (AMDGPU).
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fopenmp -fopenmp-is-target-device \
// RUN:   -emit-cir -fclangir %s -o - \
// RUN:   | FileCheck %s --check-prefix=CIR-DEVICE

// Host-side lowering to LLVM IR.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM-HOST,LLVM-HOST-CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM-HOST,LLVM-HOST-OGCG

// Device-side lowering to LLVM IR: compiled in two steps to mirror the
// offloading driver.
// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -fopenmp-targets=amdgcn-amd-amdhsa \
// RUN:   -fclangir -emit-llvm-bc %s -o %t-cir-host.bc
// RUN: %clang_cc1 -fopenmp -triple x86_64-linux-gnu -fopenmp-targets=amdgcn-amd-amdhsa \
// RUN:   -emit-llvm-bc %s -o %t-ogcg-host.bc
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fopenmp -fopenmp-is-target-device \
// RUN:   -fopenmp-host-ir-file-path %t-cir-host.bc \
// RUN:   -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM-DEVICE,LLVM-DEVICE-CIR
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fopenmp -fopenmp-is-target-device \
// RUN:   -fopenmp-host-ir-file-path %t-ogcg-host.bc \
// RUN:   -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefixes=LLVM-DEVICE,LLVM-DEVICE-OGCG

#define N 256

// A simple built-in `+` reduction on a scalar integer and a scalar float. The
// reduction is carried by the `teams` and (composite) `wsloop` directives,
// and each directive rebinds the reduction variable to its own private block
// argument. The `parallel` and `distribute` directives carry no reduction.
int reduction_add(void) {
  int sum = 0;
  float fsum = 0.0f;
#pragma omp target teams distribute parallel for map(tofrom : sum, fsum) \
    reduction(+ : sum) reduction(+ : fsum)
  for (int i = 0; i < N; ++i) {
    sum += i;
    fsum += (float)i;
  }
  return sum;
}

// CIR-HOST-LABEL: cir.func{{.*}}@reduction_add
// The reduction variables are mapped into the target region ...
// CIR-HOST: omp.target
// CIR-HOST-SAME: map_entries({{.*}}%[[SUM_MAP:[0-9a-z_]+]] -> %[[SUM_A0:[0-9a-z_]+]], %[[FSUM_MAP:[0-9a-z_]+]] -> %[[FSUM_A0:[0-9a-z_]+]] : {{.*}}!cir.ptr<!s32i>, !cir.ptr<!cir.float>)
// ... then the teams directive carries the reduction on the mapped accumulators.
// CIR-HOST: omp.teams reduction(byref @".omp.reduction.add.byref.int<s, 32>" %[[SUM_A0]] -> %[[SUM_A1:[0-9a-z_]+]], byref @".omp.reduction.add.byref.float" %[[FSUM_A0]] -> %[[FSUM_A1:[0-9a-z_]+]] : !cir.ptr<!s32i>, !cir.ptr<!cir.float>) {
// The parallel and distribute directives carry no reduction (the `private`
// block argument on `parallel` is the composite loop's shared counter).
// CIR-HOST: omp.parallel private
// CIR-HOST: omp.distribute {
// The composite wsloop carries the reduction on the teams-private copies.
// CIR-HOST: omp.wsloop reduction(byref @".omp.reduction.add.byref.int<s, 32>" %[[SUM_A1]] -> %[[SUM_A2:[0-9a-z_]+]], byref @".omp.reduction.add.byref.float" %[[FSUM_A1]] -> %[[FSUM_A2:[0-9a-z_]+]] : !cir.ptr<!s32i>, !cir.ptr<!cir.float>) {
// CIR-HOST: omp.loop_nest
// The loop body reads and updates the innermost (wsloop-private) copies.
// CIR-HOST: cir.load {{.*}}%[[SUM_A2]]
// CIR-HOST: cir.add
// CIR-HOST: cir.store {{.*}}%[[SUM_A2]]
// CIR-HOST: cir.load {{.*}}%[[FSUM_A2]]
// CIR-HOST: cir.fadd
// CIR-HOST: cir.store {{.*}}%[[FSUM_A2]]
// CIR-HOST: {omp.composite}
// CIR-HOST: {omp.composite}

// The declare_reduction ops implement `+` by reference, replaying Sema's
// expressions: alloc allocates the private copy, init stores the private
// copy's initializer into it, and the combiner emits `lhs = lhs + rhs` through
// its two pointer arguments.
// CIR-HOST: omp.declare_reduction @".omp.reduction.add.byref.int<s, 32>" byref_element_type(!s32i) : !cir.ptr<!s32i> alloc {
// CIR-HOST:   %[[I_ALLOC:.*]] = cir.alloca "sum" align(4) : !cir.ptr<!s32i>
// CIR-HOST:   omp.yield(%[[I_ALLOC]] : !cir.ptr<!s32i>)
// CIR-HOST: } init {
// CIR-HOST: ^bb0(%[[I_MOLD:.*]]: !cir.ptr<!s32i>{{.*}}, %[[I_PRIV:.*]]: !cir.ptr<!s32i>{{.*}}):
// CIR-HOST:   %[[I_ID:.*]] = cir.const #cir.int<0> : !s32i
// CIR-HOST:   cir.store align(4) %[[I_ID]], %[[I_PRIV]] : !s32i, !cir.ptr<!s32i>
// CIR-HOST:   omp.yield(%[[I_PRIV]] : !cir.ptr<!s32i>)
// CIR-HOST: } combiner {
// CIR-HOST: ^bb0(%[[I_L:.*]]: !cir.ptr<!s32i>{{.*}}, %[[I_R:.*]]: !cir.ptr<!s32i>{{.*}}):
// CIR-HOST:   %[[I_LV:.*]] = cir.load align(4) %[[I_L]] : !cir.ptr<!s32i>, !s32i
// CIR-HOST:   %[[I_RV:.*]] = cir.load align(4) %[[I_R]] : !cir.ptr<!s32i>, !s32i
// CIR-HOST:   %[[I_SUM:.*]] = cir.add nsw %[[I_LV]], %[[I_RV]] : !s32i
// CIR-HOST:   cir.store align(4) %[[I_SUM]], %[[I_L]] : !s32i, !cir.ptr<!s32i>
// CIR-HOST:   omp.yield(%[[I_L]] : !cir.ptr<!s32i>)
// CIR-HOST: }
// CIR-HOST: omp.declare_reduction @".omp.reduction.add.byref.float" byref_element_type(!cir.float) : !cir.ptr<!cir.float> alloc {
// CIR-HOST:   %[[F_ALLOC:.*]] = cir.alloca "fsum" align(4) : !cir.ptr<!cir.float>
// CIR-HOST:   omp.yield(%[[F_ALLOC]] : !cir.ptr<!cir.float>)
// CIR-HOST: } init {
// CIR-HOST: ^bb0(%[[F_MOLD:.*]]: !cir.ptr<!cir.float>{{.*}}, %[[F_PRIV:.*]]: !cir.ptr<!cir.float>{{.*}}):
// CIR-HOST:   %[[F_ZERO:.*]] = cir.const #cir.int<0> : !s32i
// CIR-HOST:   %[[F_ID:.*]] = cir.cast int_to_float %[[F_ZERO]] : !s32i -> !cir.float
// CIR-HOST:   cir.store align(4) %[[F_ID]], %[[F_PRIV]] : !cir.float, !cir.ptr<!cir.float>
// CIR-HOST:   omp.yield(%[[F_PRIV]] : !cir.ptr<!cir.float>)
// CIR-HOST: } combiner {
// CIR-HOST: ^bb0(%[[F_L:.*]]: !cir.ptr<!cir.float>{{.*}}, %[[F_R:.*]]: !cir.ptr<!cir.float>{{.*}}):
// CIR-HOST:   %[[F_LV:.*]] = cir.load align(4) %[[F_L]] : !cir.ptr<!cir.float>, !cir.float
// CIR-HOST:   %[[F_RV:.*]] = cir.load align(4) %[[F_R]] : !cir.ptr<!cir.float>, !cir.float
// CIR-HOST:   %[[F_SUM:.*]] = cir.fadd %[[F_LV]], %[[F_RV]] : !cir.float
// CIR-HOST:   cir.store align(4) %[[F_SUM]], %[[F_L]] : !cir.float, !cir.ptr<!cir.float>
// CIR-HOST:   omp.yield(%[[F_L]] : !cir.ptr<!cir.float>)
// CIR-HOST: }

// On the device the private copy is allocated in the alloca address space
// and cast to the generic address space of the reduction variable.
// CIR-DEVICE-LABEL: cir.func{{.*}}@reduction_add
// CIR-DEVICE: omp.teams reduction(byref @".omp.reduction.add.byref.int<s, 32>" {{.*}}, byref @".omp.reduction.add.byref.float" {{.*}} : !cir.ptr<!s32i>, !cir.ptr<!cir.float>) {
// CIR-DEVICE: omp.wsloop reduction(byref @".omp.reduction.add.byref.int<s, 32>" {{.*}}, byref @".omp.reduction.add.byref.float" {{.*}} : !cir.ptr<!s32i>, !cir.ptr<!cir.float>) {
// CIR-DEVICE: omp.declare_reduction @".omp.reduction.add.byref.int<s, 32>" byref_element_type(!s32i) : !cir.ptr<!s32i> alloc {
// CIR-DEVICE:   %[[D_ALLOC:.*]] = cir.alloca "sum" align(4) : !cir.ptr<!s32i, target_address_space(5)>
// CIR-DEVICE:   %[[D_CAST:.*]] = cir.cast address_space %[[D_ALLOC]] : !cir.ptr<!s32i, target_address_space(5)> -> !cir.ptr<!s32i>
// CIR-DEVICE:   omp.yield(%[[D_CAST]] : !cir.ptr<!s32i>)
// CIR-DEVICE: omp.declare_reduction @".omp.reduction.add.byref.float" byref_element_type(!cir.float) : !cir.ptr<!cir.float> alloc {

// The composite `distribute parallel for` combines its per-thread partial
// sums once per team (inside the outlined parallel region), and the `teams`
// directive combines the per-team partial sums once more (back in the
// outlined teams region). Both paths therefore emit two runtime reduce
// calls, but through different entry points: CIR always calls the blocking
// `__kmpc_reduce` (pairing it with its own explicit barriers around the
// wsloop), while OGCG calls `__kmpc_reduce_nowait` (relying on the loop's
// own implicit barrier instead). Neither path implements the possible
// "atomic" reduction outcome (runtime return value 2) for this type: CIR
// marks it unreachable, while OGCG lowers it to an `atomicrmw`.
// LLVM-HOST-LABEL: define internal void @__omp_offloading_{{.*}}_reduction_add_l{{[0-9]+}}(
// LLVM-HOST:         call void (ptr, i32, ptr, ...) @__kmpc_fork_teams(ptr @{{.*}}, i32 {{[0-9]+}}, ptr @[[TEAMS:[^,]+]],
// LLVM-HOST:       define internal void @[[TEAMS]](
// LLVM-HOST:         call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr @{{.*}}, i32 {{[0-9]+}}, ptr @[[PAR:[^,]+]],
// CIR emits the forked body right after the teams body and the cross-team
// combine after it; OGCG emits the cross-team combine in the teams body first.
// LLVM-HOST-CIR:   define internal void @[[PAR]](
// LLVM-HOST-CIR-COUNT-2: call i32 @__kmpc_reduce(
// LLVM-HOST-CIR:     i32 2, label %[[ATOMIC:.*]]
// LLVM-HOST-CIR:   [[ATOMIC]]:
// LLVM-HOST-CIR-NEXT: unreachable
// LLVM-HOST-OGCG:    call i32 @__kmpc_reduce_nowait(
// LLVM-HOST-OGCG:    atomicrmw add ptr %{{.*}}, i32 %{{.*}} monotonic, align 4
// LLVM-HOST-OGCG:    atomicrmw fadd ptr %{{.*}}, float %{{.*}} monotonic, align 4
// LLVM-HOST-OGCG:  define internal void @[[PAR]](
// LLVM-HOST-OGCG:    call i32 @__kmpc_reduce_nowait(
// LLVM-HOST-OGCG:    atomicrmw add ptr %{{.*}}, i32 %{{.*}} monotonic, align 4
// LLVM-HOST-OGCG:    atomicrmw fadd ptr %{{.*}}, float %{{.*}} monotonic, align 4

// Device kernel entry: __kmpc_target_init/__kmpc_target_deinit and the
// user_code.entry split are identical on both paths. The teams body is
// called directly (no runtime fork needed for `teams`/`distribute`), and
// itself forks the `parallel` body through __kmpc_parallel_60. The teams
// body then combines across teams via __kmpc_gpu_xteam_reduce_nowait, while
// the forked (composite wsloop) body combines across threads within a team
// via __kmpc_nvptx_parallel_reduce_nowait_v2.
// LLVM-DEVICE-LABEL: define weak_odr protected amdgpu_kernel void @__omp_offloading_{{.*}}_reduction_add_l
// LLVM-DEVICE:         call i32 @__kmpc_target_init(
// LLVM-DEVICE:         br i1 %{{.*}}, label %[[USER_CODE:[^,]+]], label %{{.*}}
// LLVM-DEVICE:       {{^}}[[USER_CODE]]:
// LLVM-DEVICE:         call void @[[DEV_TEAMS:__omp_offloading_[^(]+]](
// LLVM-DEVICE:       define internal void @[[DEV_TEAMS]](
// LLVM-DEVICE:         call void @__kmpc_parallel_60(ptr {{.*}}, i32 {{.*}}, i32 1, i32 -1, i32 -1, ptr @[[DEV_PAR:[^,]+]], ptr null,
// CIR emits the forked body right after the teams body and the cross-team
// combine after it; OGCG emits the cross-team combine in the teams body first.
// LLVM-DEVICE-CIR:   define internal void @[[DEV_PAR]](
// LLVM-DEVICE:         call i32 @__kmpc_gpu_xteam_reduce_nowait(
// LLVM-DEVICE-OGCG:  define internal void @[[DEV_PAR]](
// LLVM-DEVICE:         call i32 @__kmpc_nvptx_parallel_reduce_nowait_v2(
