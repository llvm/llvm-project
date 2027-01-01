// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 \
// RUN:   -fopenmp-metadirective-runtime-selection -x c++ \
// RUN:   -triple x86_64-unknown-linux -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -fopenmp -fopenmp-version=52 \
// RUN:   -fopenmp-metadirective-runtime-selection -x c++ \
// RUN:   -triple x86_64-unknown-linux -emit-pch -o %t %s
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=52 \
// RUN:   -fopenmp-metadirective-runtime-selection -x c++ \
// RUN:   -triple x86_64-unknown-linux -include-pch %t -emit-llvm %s -o - \
// RUN:   | FileCheck %s
// expected-no-diagnostics

#ifndef HEADER
#define HEADER

void bar();

// The condition selects the 'when' variant; otherwise the 'otherwise' variant
// runs.
// CHECK-LABEL: define {{.*}}void @_Z14when_otherwisei(
// CHECK:       [[FLAG:%.*]] = load i32, ptr %flag.addr
// CHECK-NEXT:  [[COND:%.*]] = icmp ne i32 [[FLAG]], 0
// CHECK-NEXT:  br i1 [[COND]], label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK-NEXT:  br label %[[END:omp.metadirective.end[0-9]*]]
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       br label %[[END]]
// CHECK:       [[END]]:
// CHECK-NEXT:  ret void
void when_otherwise(int flag) {
#pragma omp metadirective when(user={condition(flag)}: parallel) otherwise(single)
  bar();
}

// 'when' clauses are tried in order; the first true condition wins.
// CHECK-LABEL: define {{.*}}void @_Z9two_whensii(
// CHECK:       [[A:%.*]] = load i32, ptr %a.addr
// CHECK-NEXT:  [[CONDA:%.*]] = icmp ne i32 [[A]], 0
// CHECK-NEXT:  br i1 [[CONDA]], label %[[V0:omp.metadirective.variant[0-9]*]], label %[[ELSE0:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE0]]:
// CHECK-NEXT:  [[B:%.*]] = load i32, ptr %b.addr
// CHECK-NEXT:  [[CONDB:%.*]] = icmp ne i32 [[B]], 0
// CHECK-NEXT:  br i1 [[CONDB]], label %[[V1:omp.metadirective.variant[0-9]*]], label %[[ELSE1:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE1]]:
// CHECK-NEXT:  br label %[[V2:omp.metadirective.variant[0-9]*]]
// CHECK:       [[V0]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[V1]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[V2]]:
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_Z3barv()
// CHECK-NEXT:  br label %[[END:omp.metadirective.end[0-9]*]]
// CHECK:       [[END]]:
// CHECK-NEXT:  ret void
void two_whens(int a, int b) {
#pragma omp metadirective when(user={condition(a)}: parallel) \
                          when(user={condition(b)}: single) otherwise()
  bar();
}

// Without 'otherwise', the associated statement runs when no condition holds.
// CHECK-LABEL: define {{.*}}void @_Z12no_otherwisei(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_Z3barv()
// CHECK-NEXT:  br label %[[END:omp.metadirective.end[0-9]*]]
// CHECK:       [[END]]:
// CHECK-NEXT:  ret void
void no_otherwise(int flag) {
#pragma omp metadirective when(user={condition(flag)}: parallel)
  bar();
}

// vendor(llvm) always matches, so 'parallel' is always selected.
// CHECK-LABEL: define {{.*}}void @_Z18static_match_firsti(
// CHECK-NOT:   icmp
// CHECK:       br label %[[SEL:omp.metadirective.variant[0-9]*]]
// CHECK:       [[SEL]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       omp.metadirective.variant{{[0-9]+}}:{{.*}}No predecessors!
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       omp.metadirective.variant{{[0-9]+}}:{{.*}}No predecessors!
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_Z3barv()
void static_match_first(int flag) {
#pragma omp metadirective when(implementation={vendor(llvm)}: parallel) \
                          when(user={condition(flag)}: single) otherwise()
  bar();
}

// vendor(amd) never matches, so its variant is never selected.
// CHECK-LABEL: define {{.*}}void @_Z14static_nomatchi(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       omp.metadirective.variant{{[0-9]*}}:{{.*}}No predecessors!
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_Z3barv()
void static_nomatch(int flag) {
#pragma omp metadirective when(implementation={vendor(amd)}: parallel) \
                          when(user={condition(flag)}: single) otherwise()
  bar();
}

// vendor(llvm) runs when the condition fails; plain bar() is never called.
// CHECK-LABEL: define {{.*}}void @_Z17static_match_lasti(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       omp.metadirective.variant{{[0-9]+}}:{{.*}}No predecessors!
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_Z3barv()
void static_match_last(int flag) {
#pragma omp metadirective when(user={condition(flag)}: single) \
                          when(implementation={vendor(llvm)}: parallel)
  bar();
}

// kind(host) scores higher than the condition, so 'parallel' always wins.
// CHECK-LABEL: define {{.*}}void @_Z18device_kind_secondi(
// CHECK-NOT:   icmp
// CHECK:       br label %[[SEL:omp.metadirective.variant[0-9]*]]
// CHECK:       omp.metadirective.variant{{[0-9]*}}:{{.*}}No predecessors!
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[SEL]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
void device_kind_second(int flag) {
#pragma omp metadirective when(user={condition(flag)}: single) \
                          when(device={kind(host)}: parallel)
  bar();
}

// score(5) makes the second variant the first one tried.
// CHECK-LABEL: define {{.*}}void @_Z14score_reordersi(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
void score_reorders(int flag) {
#pragma omp metadirective when(implementation={vendor(llvm)}: parallel) \
    when(user={condition(flag)}, implementation={vendor(score(5): llvm)}: single)
  bar();
}

void baz(int);

// Loop variants: each one runs its own loop.
// CHECK-LABEL: define {{.*}}void @_Z13loop_variantsii(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call({{.*}}@_Z13loop_variantsii.omp_outlined
// CHECK:       [[OTHER]]:
// CHECK:       call void @__kmpc_for_static_init_4(
// CHECK:       call void @_Z3bazi(
// CHECK:       call void @__kmpc_for_static_fini(
// CHECK:       call void @__kmpc_barrier(
// CHECK:       define internal void @_Z13loop_variantsii.omp_outlined(
// CHECK:       call void @__kmpc_for_static_init_4(
// CHECK:       call void @_Z3bazi(
// CHECK:       call void @__kmpc_for_static_fini(
void loop_variants(int flag, int n) {
#pragma omp metadirective when(user={condition(flag)}: parallel for) otherwise(for)
  for (int i = 0; i < n; ++i)
    baz(i);
}

// A metadirective inside a variant of another one. The empty 'otherwise()'
// runs the block, so the inner metadirective runs on both paths.
// CHECK-LABEL: define {{.*}}void @_Z6nestedii(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call({{.*}}@_Z6nestedii.omp_outlined, ptr %b.addr)
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  {{%.*}} = load i32, ptr %b.addr
// CHECK-NEXT:  {{%.*}} = icmp ne i32
// CHECK-NEXT:  br i1 {{.*}}, label %[[IWHEN:omp.metadirective.variant[0-9]*]], label %[[IELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[IELSE]]:
// CHECK-NEXT:  br label %[[IOTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[IWHEN]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[IOTHER]]:
// CHECK-NEXT:  call i32 @__kmpc_masked(
// CHECK:       define internal void @_Z6nestedii.omp_outlined(
// CHECK:       br i1 {{.*}}, label %[[OWHEN:omp.metadirective.variant[0-9]*]], label %[[OELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[OELSE]]:
// CHECK-NEXT:  br label %[[OOTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[OWHEN]]:
// CHECK:       call i32 @__kmpc_single(
// CHECK:       [[OOTHER]]:
// CHECK:       call i32 @__kmpc_masked(
void nested(int a, int b) {
#pragma omp metadirective when(user={condition(a)}: parallel) otherwise()
  {
#pragma omp metadirective when(user={condition(b)}: single) otherwise(masked)
    bar();
  }
}

// construct={parallel} matches inside the parallel region and scores higher,
// so 'single' is always selected.
// CHECK-LABEL: define internal void @_Z12runtime_pathi.omp_outlined(
// CHECK-NOT:   icmp
// CHECK:       br label %[[SEL:omp.metadirective.variant[0-9]*]]
// CHECK:       [[SEL]]:
// CHECK:       call i32 @__kmpc_single(
// CHECK:       omp.metadirective.variant{{[0-9]+}}:{{.*}}No predecessors!
// CHECK:       call i32 @__kmpc_masked(
void runtime_path(int flag) {
#pragma omp parallel
  {
#pragma omp metadirective when(construct={parallel}: single) \
                          when(user={condition(flag)}: masked)
    bar();
  }
}

// A standalone variant runs its directive and then the shared statement.
// CHECK-LABEL: define internal void @_Z5mixedi.omp_outlined(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK:       call void @__kmpc_barrier(
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[OTHER]]:
// CHECK:       call i32 @__kmpc_single(
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_Z3barv()
// CHECK-NEXT:  br label %[[END:omp.metadirective.end[0-9]*]]
// CHECK:       [[END]]:
// CHECK-NEXT:  ret void
void mixed(int flag) {
#pragma omp parallel
  {
#pragma omp metadirective when(user={condition(flag)}: barrier) otherwise(single)
    bar();
  }
}

// All variants are standalone: the statement runs once, after the selection.
// CHECK-LABEL: define internal void @_Z14all_standalonei.omp_outlined(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK:       call void @__kmpc_barrier(
// CHECK-NEXT:  br label %[[END:omp.metadirective.end[0-9]*]]
// CHECK:       [[OTHER]]:
// CHECK:       call i32 @__kmpc_omp_taskyield(
// CHECK-NEXT:  br label %[[END]]
// CHECK:       [[END]]:
// CHECK-NEXT:  call void @_Z3barv()
// CHECK-NEXT:  ret void
void all_standalone(int flag) {
#pragma omp parallel
  {
#pragma omp metadirective when(user={condition(flag)}: barrier) otherwise(taskyield)
    bar();
  }
}

// Equal scores keep the clause order, even if one selector is a superset
// (OpenMP 6.0 [9.4]).
// CHECK-LABEL: define {{.*}}void @_Z9tie_orderii(
// CHECK-NOT:   load i32, ptr %b.addr
// CHECK:       [[A:%.*]] = load i32, ptr %a.addr
// CHECK-NEXT:  icmp ne i32 [[A]], 0
// CHECK:       load i32, ptr %b.addr
void tie_order(int a, int b) {
#pragma omp metadirective when(user={condition(a)}: parallel) \
    when(user={condition(b)}, implementation={vendor(llvm)}: single)
  bar();
}

// OpenMP 6.0 [9.3]: a strict subset of another selector scores zero.
// CHECK-LABEL: define {{.*}}void @_Z9same_condi(
// CHECK:       br i1 %{{.*}}, label %[[FIRST:[a-z0-9.]+]], label %
// CHECK:       [[FIRST]]:
// CHECK-NEXT:  call {{.*}} @__kmpc_single(
void same_cond(int x) {
#pragma omp metadirective when(user={condition(x)}: parallel) \
    when(user={condition(x)}, implementation={vendor(llvm)}: single)
  bar();
}

int g();

// Conditions with side effects are never the same condition, so the
// clauses keep their order (OpenMP 6.0 [9.4]).
// CHECK-LABEL: define {{.*}}void @_Z11side_effectv(
// CHECK:       call {{.*}}i32 @_Z1gv()
// CHECK:       br i1 {{.*}}, label %[[FIRST:omp.metadirective.variant[0-9]*]], label %
// CHECK:       [[FIRST]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
void side_effect() {
#pragma omp metadirective when(user={condition(g())}: parallel) \
    when(user={condition(g())}, implementation={vendor(llvm)}: single)
  bar();
}

// condition(0) never applies, so it is not checked at runtime.
// CHECK-LABEL: define {{.*}}void @_Z11const_falsei(
// CHECK-NOT:   br i1 false
// CHECK:       [[A:%.*]] = load i32, ptr %a.addr
// CHECK-NEXT:  icmp ne i32 [[A]], 0
void const_false(int a) {
#pragma omp metadirective when(user={condition(0)}: parallel) \
    when(user={condition(a)}: single)
  bar();
}

// condition(1) always applies, so it ends the chain without a check.
// CHECK-LABEL: define {{.*}}void @_Z10const_truei(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[ONE:omp.metadirective.variant[0-9]*]]
// CHECK:       [[ONE]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
void const_true(int a) {
#pragma omp metadirective when(user={condition(a)}: parallel) \
    when(user={condition(1)}: single)
  bar();
}

// condition(1) and condition(x) are different conditions, so neither variant
// is a subset of the other and the clause order decides.
// CHECK-LABEL: define {{.*}}void @_Z16const_cond_firsti(
// CHECK-NOT:   icmp
// CHECK:       br label %[[SEL:omp.metadirective.variant[0-9]*]]
// CHECK:       [[SEL]]:
// CHECK-NEXT:  call i32 @__kmpc_omp_taskyield(
void const_cond_first(int x) {
#pragma omp metadirective when(user={condition(1)}: taskyield) \
    when(user={condition(x)}, implementation={vendor(llvm)}: taskwait)
}

// CHECK-LABEL: define {{.*}}void @_Z18runtime_cond_firsti(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call i32 @__kmpc_omp_taskyield(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call i32 @__kmpc_omp_taskwait(
void runtime_cond_first(int x) {
#pragma omp metadirective when(user={condition(x)}: taskyield) \
    when(user={condition(1)}, implementation={vendor(llvm)}: taskwait)
}

// match_none: the variant runs when the condition is false.
// CHECK-LABEL: define {{.*}}void @_Z10match_nonei(
// CHECK:       br i1 {{.*}}, label %[[ELSE:omp.metadirective.else[0-9]*]], label %[[WHEN:omp.metadirective.variant[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[OTHER]]:
// CHECK:       call i32 @__kmpc_single(
void match_none(int a) {
#pragma omp metadirective when(implementation={extension(match_none)}, \
    user={condition(a)}: parallel) otherwise(single)
  bar();
}

// match_any: vendor(llvm) matches, so the condition is not checked.
// CHECK-LABEL: define {{.*}}void @_Z16match_any_statici(
// CHECK-NOT:   load i32, ptr %a.addr
// CHECK:       br label %[[WHEN:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
void match_any_static(int a) {
#pragma omp metadirective when(implementation={vendor(llvm), \
    extension(match_any)}, user={condition(a)}: parallel) otherwise(single)
  bar();
}

// match_any: vendor(amd) does not match, so the condition decides.
// CHECK-LABEL: define {{.*}}void @_Z14match_any_condi(
// CHECK:       [[A:%.*]] = load i32, ptr %a.addr
// CHECK-NEXT:  icmp ne i32 [[A]], 0
// CHECK-NEXT:  br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
void match_any_cond(int a) {
#pragma omp metadirective when(implementation={vendor(amd), \
    extension(match_any)}, user={condition(a)}: parallel) otherwise(single)
  bar();
}

// match_any: with the same condition, the first clause is a strict subset of
// the second, so the second always wins.
// CHECK-LABEL: define {{.*}}void @_Z19match_any_same_condi(
// CHECK-NOT:   icmp
// CHECK:       br label %[[SEL:omp.metadirective.variant[0-9]*]]
// CHECK:       [[SEL]]:
// CHECK:       call i32 @__kmpc_single(
void match_any_same_cond(int a) {
#pragma omp metadirective \
    when(implementation={extension(match_any)}, user={condition(a)}: \
         parallel) \
    when(implementation={vendor(llvm), extension(match_any)}, \
         user={condition(a)}: single)
  bar();
}

// match_any: different runtime conditions keep clause order even when static
// traits match.
// CHECK-LABEL: define {{.*}}void @_Z19match_any_diff_condii(
// CHECK-NOT:   icmp
// CHECK:       br label %[[SEL:omp.metadirective.variant[0-9]*]]
// CHECK:       [[SEL]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
void match_any_diff_cond(int a, int b) {
#pragma omp metadirective \
    when(implementation={vendor(score(1): llvm), extension(match_any)}, \
         user={condition(a)}: parallel) \
    when(implementation={vendor(llvm), extension(match_any)}, \
         device={kind(host)}, user={condition(b)}: single)
  bar();
}

// 'target update' is standalone: it runs the shared statement.
// CHECK-LABEL: define {{.*}}void @_Z13target_updateiPi(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_Z3barv()
void target_update(int a, int *p) {
#pragma omp metadirective when(user={condition(a)}: target update to(p[0:1])) otherwise(parallel)
  bar();
}

struct S { S(); ~S(); };

// The shared statement's object is destroyed in its own block.
// CHECK-LABEL: define {{.*}}void @_Z11shared_decli(
// CHECK:       call void @__kmpc_barrier(
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK-NEXT:  call void @_ZN1SC1Ev(
// CHECK-NEXT:  call void @_ZN1SD1Ev(
// CHECK-NEXT:  br label %[[END:omp.metadirective.end[0-9]*]]
// CHECK:       [[END]]:
// CHECK-NEXT:  ret void
void shared_decl(int flag) {
#pragma omp metadirective when(user={condition(flag)}: barrier) otherwise(parallel)
  S s;
}

// Variants without an associated statement share one copy of it.
// CHECK-LABEL: define {{.*}}void @_Z12shared_labelii(
// CHECK:       call void @__kmpc_barrier(
// CHECK-NEXT:  br label %[[STMT:omp.metadirective.stmt[0-9]*]]
// CHECK:       [[STMT]]:
// CHECK:       call void @_Z3barv()
void shared_label(int a, int b) {
#pragma omp metadirective when(user={condition(a)}: barrier) \
                          when(user={condition(b)}: parallel)
  {
  L:
    bar();
  }
}

// The statement stays in the 'if' body when no variant takes it.
// CHECK-LABEL: define {{.*}}void @_Z7if_bodyii(
// CHECK:       if.then:
// CHECK:       omp.metadirective.stmt{{[0-9]*}}:
// CHECK-NEXT:  store i32 1, ptr %x
// CHECK:       if.end:
// CHECK-NOT:   store i32 1
// CHECK:       ret void
void if_body(int c, int a) {
  int x = 0;
  if (c)
#pragma omp metadirective when(user={condition(a)}: nothing)
    x = 1;
}

// A non-constant score makes the variant inapplicable, as at compile time.
// CHECK-LABEL: define {{.*}}void @_Z15non_const_scoreii(
// CHECK-NOT:   icmp
// CHECK:       br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       omp.metadirective.variant{{[0-9]*}}:{{.*}}No predecessors!
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
void non_const_score(int a, int s) {
#pragma omp metadirective when(implementation={vendor(score(s): llvm)}, \
    user={condition(a)}: parallel) otherwise(single)
  bar();
}

// match_any: a non-constant score also makes the variant inapplicable, so
// only the condition of the second clause decides.
// CHECK-LABEL: define {{.*}}void @_Z24match_any_nonconst_scoreii(
// CHECK:       [[A:%.*]] = load i32, ptr %a.addr
// CHECK-NEXT:  [[CMP:%.*]] = icmp ne i32 [[A]], 0
// CHECK-NEXT:  br i1 [[CMP]], label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       omp.metadirective.variant{{[0-9]*}}:{{.*}}No predecessors!
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call i32 @__kmpc_masked(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
void match_any_nonconst_score(int a, int s) {
#pragma omp metadirective \
    when(implementation={vendor(score(s): llvm), extension(match_any)}: \
         parallel) \
    when(user={condition(a)}: masked) otherwise(single)
  bar();
}

// match_none: a non-constant score also makes the variant inapplicable, so
// its condition is not checked.
// CHECK-LABEL: define {{.*}}void @_Z25match_none_nonconst_scoreii(
// CHECK-NOT:   icmp
// CHECK:       br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       omp.metadirective.variant{{[0-9]*}}:{{.*}}No predecessors!
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
void match_none_nonconst_score(int a, int s) {
#pragma omp metadirective \
    when(implementation={vendor(score(s): amd), extension(match_none)}, \
         user={condition(a)}: parallel) otherwise(single)
  bar();
}

// All three clauses tie. The first is a strict subset of the third only while
// c is true; when c is false it applies again and comes before the second.
// CHECK-LABEL: define {{.*}}void @_Z11tied_subsetii(
// CHECK:       [[C:%.*]] = load i32, ptr %c.addr
// CHECK-NEXT:  [[CC:%.*]] = icmp ne i32 [[C]], 0
// CHECK-NEXT:  br i1 [[CC]], label %[[CTRUE:omp.metadirective.cond[0-9]*]], label %[[CFALSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[CTRUE]]:
// CHECK-NEXT:  [[B:%.*]] = load i32, ptr %b.addr
// CHECK-NEXT:  [[BC:%.*]] = icmp ne i32 [[B]], 0
// CHECK-NEXT:  br i1 [[BC]], label %[[SINGLE:omp.metadirective.variant[0-9]*]], label %[[BFALSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[BFALSE]]:
// CHECK-NEXT:  br label %[[MASKED:omp.metadirective.variant[0-9]*]]
// CHECK:       [[CFALSE]]:
// CHECK-NEXT:  br label %[[PAR:omp.metadirective.variant[0-9]*]]
// CHECK:       [[PAR]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[SINGLE]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[MASKED]]:
// CHECK-NEXT:  call i32 @__kmpc_masked(
void tied_subset(int b, int c) {
#pragma omp metadirective \
    when(implementation={vendor(llvm)}: parallel) \
    when(user={condition(b)}: single) \
    when(implementation={vendor(llvm)}, user={condition(c)}: masked)
  bar();
}

// Two score groups: when a is false, the second group is checked in the same
// block, and its split on c needs no extra block.
// CHECK-LABEL: define {{.*}}void @_Z16two_score_groupsii(
// CHECK:       [[A:%.*]] = load i32, ptr %a.addr
// CHECK-NEXT:  [[AC:%.*]] = icmp ne i32 [[A]], 0
// CHECK-NEXT:  br i1 [[AC]], label %[[PAR:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  [[C:%.*]] = load i32, ptr %c.addr
// CHECK-NEXT:  [[CC:%.*]] = icmp ne i32 [[C]], 0
// CHECK-NEXT:  br i1 [[CC]], label %[[CTRUE:omp.metadirective.cond[0-9]*]], label %[[CFALSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[CTRUE]]:
// CHECK-NEXT:  br label %[[MASKED:omp.metadirective.variant[0-9]*]]
// CHECK:       [[CFALSE]]:
// CHECK-NEXT:  br label %[[SINGLE:omp.metadirective.variant[0-9]*]]
// CHECK:       [[PAR]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[SINGLE]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[MASKED]]:
// CHECK-NEXT:  call i32 @__kmpc_masked(
void two_score_groups(int a, int c) {
#pragma omp metadirective \
    when(implementation={vendor(score(5): llvm)}, user={condition(a)}: \
         parallel) \
    when(implementation={vendor(llvm)}: single) \
    when(implementation={vendor(llvm)}, user={condition(c)}: masked)
  bar();
}

int f();

// As in tied_subset, but the conditions call functions: g() is called first,
// and f() only when g() returns true (OpenMP 6.0 [9.4.1]).
// CHECK-LABEL: define {{.*}}void @_Z17side_effect_orderv(
// CHECK-NOT:   @_Z1fv(
// CHECK:       call noundef i32 @_Z1gv()
// CHECK:       br i1 {{.*}}, label %[[GTRUE:omp.metadirective.cond[0-9]*]], label %[[GFALSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[GTRUE]]:
// CHECK-NEXT:  call noundef i32 @_Z1fv()
// CHECK:       br i1 {{.*}}, label %[[SINGLE:omp.metadirective.variant[0-9]*]], label %[[FFALSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[FFALSE]]:
// CHECK-NEXT:  br label %[[MASKED:omp.metadirective.variant[0-9]*]]
// CHECK:       [[GFALSE]]:
// CHECK-NEXT:  br label %[[PAR:omp.metadirective.variant[0-9]*]]
// CHECK:       [[PAR]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[SINGLE]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[MASKED]]:
// CHECK-NEXT:  call i32 @__kmpc_masked(
void side_effect_order() {
#pragma omp metadirective \
    when(implementation={vendor(llvm)}: parallel) \
    when(user={condition(f())}: single) \
    when(implementation={vendor(llvm)}, user={condition(g())}: masked)
  bar();
}

// All three clauses tie. The first is a subset of the third with the same
// condition c. Once c is false, the first cannot apply either, so c is
// checked only once.
// CHECK-LABEL: define {{.*}}void @_Z15same_cond_twiceii(
// CHECK:       [[B:%.*]] = load i32, ptr %b.addr
// CHECK-NEXT:  [[BC:%.*]] = icmp ne i32 [[B]], 0
// CHECK-NEXT:  br i1 [[BC]], label %[[SINGLE:omp.metadirective.variant[0-9]*]], label %[[BFALSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[BFALSE]]:
// CHECK-NEXT:  [[C:%.*]] = load i32, ptr %c.addr
// CHECK-NEXT:  [[CC:%.*]] = icmp ne i32 [[C]], 0
// CHECK-NEXT:  br i1 [[CC]], label %[[MASKED:omp.metadirective.variant[0-9]*]], label %[[CFALSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[CFALSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       omp.metadirective.variant{{[0-9]*}}:{{.*}}No predecessors!
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[SINGLE]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
// CHECK:       [[MASKED]]:
// CHECK-NEXT:  call i32 @__kmpc_masked(
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  br label %omp.metadirective.stmt
void same_cond_twice(int b, int c) {
#pragma omp metadirective \
    when(user={condition(c)}: parallel) \
    when(user={condition(b)}: single) \
    when(implementation={vendor(llvm)}, user={condition(c)}: masked)
  bar();
}

// The second clause is match_none with the same condition c, so it applies
// when c is false, without checking c again.
// CHECK-LABEL: define {{.*}}void @_Z17same_cond_negatedi(
// CHECK:       [[C:%.*]] = load i32, ptr %c.addr
// CHECK-NEXT:  [[CC:%.*]] = icmp ne i32 [[C]], 0
// CHECK-NEXT:  br i1 [[CC]], label %[[PAR:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[SINGLE:omp.metadirective.variant[0-9]*]]
// CHECK:       [[PAR]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call(
// CHECK:       [[SINGLE]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
void same_cond_negated(int c) {
#pragma omp metadirective \
    when(user={condition(c)}: parallel) \
    when(implementation={extension(match_none)}, user={condition(c)}: single)
  bar();
}

// A condition reached through multiple conditional-superset splits is emitted
// once even when it contains a local declaration and label.
// CHECK-LABEL: define {{.*}}void @_Z14stmt_expr_condiii(
// CHECK:       phi i32 [ 0, %{{.*}} ], [ 1, %{{.*}} ]
// CHECK:       switch i32
// CHECK-NOT:   switch i32
void stmt_expr_cond(int a, int b, int c) {
#pragma omp metadirective \
    when(implementation={vendor(llvm)}: parallel) \
    when(user={condition(({ L: int t = a; t; }))}: single) \
    when(implementation={vendor(llvm)}, user={condition(b)}: masked) \
    when(implementation={vendor(llvm)}, user={condition(c)}: critical)
  bar();
}

// Instantiated template. Kept last: the instantiation may be emitted at the
// end of the file.
// CHECK-LABEL: define {{.*}}void @_Z4tmplIiEvT_(
// CHECK:       br i1 {{.*}}, label %[[WHEN:omp.metadirective.variant[0-9]*]], label %[[ELSE:omp.metadirective.else[0-9]*]]
// CHECK:       [[ELSE]]:
// CHECK-NEXT:  br label %[[OTHER:omp.metadirective.variant[0-9]*]]
// CHECK:       [[WHEN]]:
// CHECK-NEXT:  call {{.*}}@__kmpc_fork_call({{.*}}@_Z4tmplIiEvT_.omp_outlined
// CHECK:       [[OTHER]]:
// CHECK-NEXT:  call i32 @__kmpc_single(
template <typename T> void tmpl(T flag) {
#pragma omp metadirective when(user={condition(flag)}: parallel) otherwise(single)
  bar();
}
void inst() { tmpl(1); }

#endif
