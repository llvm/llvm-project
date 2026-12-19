// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fcxx-exceptions \
// RUN:   -fexceptions -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fcxx-exceptions \
// RUN:   -fexceptions -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fcxx-exceptions \
// RUN:   -fexceptions -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fcxx-exceptions \
// RUN:   -fexceptions -fignore-exceptions -fclangir -emit-cir %s -o %t-ign.cir
// RUN: FileCheck --input-file=%t-ign.cir %s --check-prefix=IGN

// IGN-NOT: cir.eh.terminate

// An exception escaping an OpenMP structured block terminates the program.

struct S {
  S();
  ~S();
};
void g();

void parallel_in_cleanup() {
  S s;
#pragma omp parallel
  g();
}

// CIR-LABEL: cir.func{{.*}} @_Z19parallel_in_cleanupv()
// CIR:         cir.cleanup.scope {
// CIR:           omp.parallel {
// CIR:             cir.try {
// CIR:               cir.call @_Z1gv()
// CIR:             } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:               cir.eh.terminate %[[TOK]] : !cir.eh_token
// CIR:         } cleanup all {
// CIR:           cir.call @_ZN1SD1Ev

// LLVM-LABEL: define internal void @_Z19parallel_in_cleanupv{{.*}}(ptr
// LLVM:         invoke void @_Z1gv()
// LLVM:         landingpad { ptr, i32 }
// LLVM-NEXT:      catch ptr null
// LLVM:         call void @__clang_call_terminate(

// Cleanups inside the region omit EH cleanups and unwind straight to terminate.
void parallel_local() {
#pragma omp parallel
  {
    S s;
    g();
  }
}

// CIR-LABEL: cir.func{{.*}} @_Z14parallel_localv()
// CIR:         omp.parallel {
// CIR:           cir.try {
// CIR:             cir.call @_ZN1SC1Ev
// CIR:             cir.cleanup.scope {
// CIR:               cir.call @_Z1gv()
// CIR:             } cleanup normal {
// CIR:               cir.call @_ZN1SD1Ev
// CIR:           } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:             cir.eh.terminate %[[TOK]] : !cir.eh_token

// Only the normal path destroys s.
// LLVM-LABEL: define internal void @_Z14parallel_localv{{.*}}(ptr
// LLVM:         call void @_ZN1SD1Ev(
// LLVM-NOT:     @_ZN1SD1Ev
// LLVM:       {{^}}}

void critical_region() {
#pragma omp critical
  g();
}

// CIR-LABEL: cir.func{{.*}} @_Z15critical_regionv()
// CIR:         omp.critical {
// CIR:           cir.try {
// CIR:             cir.call @_Z1gv()
// CIR:           } catch all (%[[TOK:.*]]: !cir.eh_token
// CIR:             cir.eh.terminate %[[TOK]] : !cir.eh_token

void target_region() {
#pragma omp target
  g();
}

// LLVM-LABEL: define internal void @__omp_offloading_{{.*}}_Z13target_regionv_l{{[0-9]+}}(ptr
// LLVM:         invoke void @_Z1gv()
// LLVM:         landingpad { ptr, i32 }
// LLVM-NEXT:      catch ptr null
// LLVM:         call void @__clang_call_terminate(

// A combined op must unconditionally execute its nested construct.
void parallel_for() {
#pragma omp parallel for
  for (int i = 0; i < 10; ++i)
    g();
}

// CIR-LABEL: cir.func{{.*}} @_Z12parallel_forv()
// CIR:         omp.parallel {
// CIR-NOT:       cir.try
// CIR:           omp.wsloop
// CIR-NEXT:        omp.loop_nest
// CIR-NEXT:          cir.try {
// CIR:                 cir.call @_Z1gv()

// A composite op must directly contain its nested leaf.
void teams_distribute_parallel_for() {
#pragma omp teams distribute parallel for
  for (int i = 0; i < 10; ++i)
    g();
}

// CIR-LABEL: cir.func{{.*}} @_Z29teams_distribute_parallel_forv()
// CIR:         omp.teams {
// CIR-NOT:       cir.try
// CIR:           omp.parallel
// CIR-NOT:         cir.try
// CIR:             omp.distribute {
// CIR-NEXT:          omp.wsloop {
// CIR-NEXT:            omp.loop_nest
// CIR-NEXT:              cir.try {
// CIR:                     cir.call @_Z1gv()
