// REQUIRES: amdgpu-registered-target

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -emit-cir -fclangir %s -o - \
// RUN:   | FileCheck %s --check-prefix=CIR-HOST
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fopenmp -fopenmp-is-target-device \
// RUN:   -emit-cir -fclangir %s -o - \
// RUN:   | FileCheck %s --check-prefix=CIR-DEVICE

// Both sides must also translate to LLVM IR.
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp \
// RUN:   -fopenmp-targets=amdgcn-amd-amdhsa -fclangir -emit-llvm-bc %s -o %t-host.bc
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fopenmp -fopenmp-is-target-device \
// RUN:   -fopenmp-host-ir-file-path %t-host.bc -fclangir -emit-llvm %s -o /dev/null

int getLB(void);
int getStep(void);
void work(int);

// Non-constant bounds and steps are stored in Sema-generated `.capture_expr.`
// and `.new_step` variables. The host evaluates them to compute the trip count
// for host_eval, and the loop inside the omp.target evaluates them again into
// its own copies, since the induction variable update can't use the host's
// copies across the isolated region.
void variable_bounds(int n, int s) {
#pragma omp target map(to: n, s)
#pragma omp parallel
#pragma omp for
  for (int i = n; i < 10 * n; i += s)
    work(i);
}

// CIR-HOST-LABEL: cir.func{{.*}}@variable_bounds
// CIR-HOST:         %[[HOST_STEP:.*]] = cir.alloca ".new_step" align(4) init : !cir.ptr<!s32i>
// CIR-HOST:         cir.store align(4) %{{.*}}, %[[HOST_STEP]]
// CIR-HOST:         %[[TRIPCOUNT_SEL:.*]] = cir.select if
// CIR-HOST:         %[[TRIPCOUNT:.*]] = cir.builtin_int_cast %[[TRIPCOUNT_SEL]] : !u32i -> i32
// CIR-HOST:         omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[AZERO:.*]], %[[TRIPCOUNT]] -> %[[ATRIPCOUNT:.*]], %{{.*}} -> %[[AONE:.*]] : i32, i32, i32) map_entries(%{{.*}} -> %[[N:.*]], %{{.*}} -> %[[S:.*]] : !cir.ptr<!s32i>, !cir.ptr<!s32i>) {
// CIR-HOST-NEXT:      omp.parallel {
// CIR-HOST:             %[[STEP:.*]] = cir.alloca ".new_step" align(4) init : !cir.ptr<!s32i>
// CIR-HOST:             %[[STEP_VAL:.*]] = cir.load align(4) %[[S]] : !cir.ptr<!s32i>, !s32i
// CIR-HOST-NEXT:        cir.store align(4) %[[STEP_VAL]], %[[STEP]]
// CIR-HOST:             omp.loop_nest (%{{.*}}) : i32 = (%[[AZERO]]) to (%[[ATRIPCOUNT]]) step (%[[AONE]]) {
// CIR-HOST:               cir.load align(4) %[[STEP]] : !cir.ptr<!s32i>, !s32i
// CIR-HOST:               cir.call @work(

// CIR-DEVICE-LABEL: cir.func{{.*}}@variable_bounds
// CIR-DEVICE:         omp.target kernel_type(spmd) map_entries(
// CIR-DEVICE:           omp.loop_nest

// The host computes the step before the loop too, so `i` reads a scratch slot.
void collapse_step_reads_outer_counter(int n) {
#pragma omp target map(to: n)
#pragma omp parallel
#pragma omp for collapse(2)
  for (int i = 1; i < n; ++i)
    for (int j = 0; j < n; j += i)
      work(j);
}

// CIR-HOST-LABEL: cir.func{{.*}}@collapse_step_reads_outer_counter
// CIR-HOST:         %[[I_TMP:.*]] = cir.alloca "tmp" align(4) : !cir.ptr<!s32i>
// CIR-HOST:         %[[HOST_STEP:.*]] = cir.alloca ".new_step" align(4) init : !cir.ptr<!s32i>
// CIR-HOST:         %[[I_VAL:.*]] = cir.load align(4) %[[I_TMP]] : !cir.ptr<!s32i>, !s32i
// CIR-HOST-NEXT:    cir.store align(4) %[[I_VAL]], %[[HOST_STEP]]
// CIR-HOST:         omp.target kernel_type(spmd) host_eval(
// CIR-HOST:           omp.loop_nest

// CIR-DEVICE-LABEL: cir.func{{.*}}@collapse_step_reads_outer_counter
// CIR-DEVICE:         omp.target kernel_type(spmd) map_entries(
// CIR-DEVICE:           omp.loop_nest

// A bound or step with side effects may evaluate differently on the host than
// in the loop's own context: here, getStep() could return
// omp_get_num_threads(), which is 1 outside the parallel region. A trip count
// computed on the host could then disagree with the step the loop uses, so the
// omp.target is a generic kernel without host_eval instead, and the loop
// computes its own trip count from a single evaluation of its bounds and step.
void dynamic_lb() {
#pragma omp target
#pragma omp parallel
#pragma omp for
  for (int i = getLB(); i < 10; ++i)
    work(i);
}

// CIR-HOST-LABEL: cir.func{{.*}}@dynamic_lb
// CIR-HOST-NEXT:    omp.target kernel_type(generic) {
// CIR-HOST-NEXT:      omp.parallel {
// CIR-HOST:             cir.call @getLB()
// CIR-HOST:             omp.loop_nest (%{{.*}}) : i32 = (%{{.*}}) to (%{{.*}}) step (%{{.*}}) {
// CIR-HOST:               cir.call @work(

// CIR-DEVICE-LABEL: cir.func{{.*}}@dynamic_lb
// CIR-DEVICE-NEXT:    omp.target kernel_type(generic) {
// CIR-DEVICE:           cir.call @getLB()
// CIR-DEVICE:           omp.loop_nest

void dynamic_step() {
#pragma omp target parallel for
  for (int i = 0; i < 10; i += getStep())
    work(i);
}

// CIR-HOST-LABEL: cir.func{{.*}}@dynamic_step
// CIR-HOST-NEXT:    omp.target kernel_type(generic) {
// CIR-HOST-NEXT:      omp.parallel {
// CIR-HOST:             cir.call @getStep()
// CIR-HOST:             omp.loop_nest

// CIR-DEVICE-LABEL: cir.func{{.*}}@dynamic_step
// CIR-DEVICE-NEXT:    omp.target kernel_type(generic) {
// CIR-DEVICE:           cir.call @getStep()
// CIR-DEVICE:           omp.loop_nest

// A parallel region without a worksharing loop isn't a target SPMD
// construct, so the omp.target is a generic kernel without host_eval, just
// like the combined `target parallel`.
void parallel_without_loop() {
#pragma omp target
#pragma omp parallel
  { work(0); }
}

// CIR-HOST-LABEL: cir.func{{.*}}@parallel_without_loop
// CIR-HOST-NEXT:    omp.target kernel_type(generic) {
// CIR-HOST-NEXT:      omp.parallel {
// CIR-HOST:             cir.call @work(

// CIR-DEVICE-LABEL: cir.func{{.*}}@parallel_without_loop
// CIR-DEVICE-NEXT:    omp.target kernel_type(generic) {
// CIR-DEVICE-NEXT:      omp.parallel {
// CIR-DEVICE:             cir.call @work(

// The composite `distribute parallel for` also emits its own copy of the
// lower bound inside the omp.target.
void variable_lb_composite(int n) {
#pragma omp target teams distribute parallel for map(to: n)
  for (int i = n; i < 10; ++i)
    work(i);
}

// CIR-HOST-LABEL: cir.func{{.*}}@variable_lb_composite
// CIR-HOST:         %[[HOST_LB:.*]] = cir.alloca ".capture_expr." align(4) init : !cir.ptr<!s32i>
// CIR-HOST:         cir.store align(4) %{{.*}}, %[[HOST_LB]]
// CIR-HOST:         omp.target kernel_type(spmd) host_eval(%{{.*}} -> %[[AZERO:.*]], %{{.*}} -> %[[ATRIPCOUNT:.*]], %{{.*}} -> %[[AONE:.*]] : i32, i32, i32) map_entries(%{{.*}} -> %[[N:.*]] : !cir.ptr<!s32i>) {
// CIR-HOST-NEXT:      omp.teams {
// CIR-HOST-NEXT:        %[[LB:.*]] = cir.alloca ".capture_expr." align(4) init : !cir.ptr<!s32i>
// CIR-HOST:             %[[LB_VAL:.*]] = cir.load align(4) %[[N]] : !cir.ptr<!s32i>, !s32i
// CIR-HOST-NEXT:        cir.store align(4) %[[LB_VAL]], %[[LB]]
// CIR-HOST:             omp.parallel
// CIR-HOST:               omp.distribute {
// CIR-HOST-NEXT:            omp.wsloop {
// CIR-HOST-NEXT:              omp.loop_nest (%{{.*}}) : i32 = (%[[AZERO]]) to (%[[ATRIPCOUNT]]) step (%[[AONE]]) {
// CIR-HOST:                     cir.load align(4) %[[LB]] : !cir.ptr<!s32i>, !s32i
// CIR-HOST:                     cir.call @work(

// CIR-DEVICE-LABEL: cir.func{{.*}}@variable_lb_composite
// CIR-DEVICE:         omp.target kernel_type(spmd) map_entries(
// CIR-DEVICE:           omp.teams {
// CIR-DEVICE:             omp.loop_nest
