// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -fsyntax-only -verify=syntax %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -emit-llvm -verify=cg -o /dev/null %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp-simd -fopenmp-version=60 -emit-llvm -verify=simd -o /dev/null %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -emit-pch -o %t %s
// RUN: not %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -include-pch %t -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=PCH-ERROR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fopenmp -fopenmp-version=60 -DBARE_ONLY -emit-llvm -o - %s | FileCheck %s --check-prefix=BARE
// simd-no-diagnostics
// syntax-no-diagnostics
// PCH-ERROR-COUNT-15: error: cannot compile this OpenMP 'nogroup' clause with an argument yet

#ifndef HEADER
#define HEADER
#ifndef BARE_ONLY
bool condition();

void false_argument() {
#pragma omp taskloop nogroup(false) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void true_argument() {
#pragma omp taskloop nogroup(true) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void runtime_argument(bool b) {
#pragma omp taskloop nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void call_argument() {
#pragma omp taskloop nogroup(condition()) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void taskloop_simd(bool b) {
#pragma omp taskloop simd nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void master_taskloop(bool b) {
#pragma omp master taskloop nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void master_taskloop_simd(bool b) {
#pragma omp master taskloop simd nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void masked_taskloop(bool b) {
#pragma omp masked taskloop nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void masked_taskloop_simd(bool b) {
#pragma omp masked taskloop simd nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void parallel_master_taskloop(bool b) {
#pragma omp parallel master taskloop nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void parallel_master_taskloop_simd(bool b) {
#pragma omp parallel master taskloop simd nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void parallel_masked_taskloop(bool b) {
#pragma omp parallel masked taskloop nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void parallel_masked_taskloop_simd(bool b) {
#pragma omp parallel masked taskloop simd nogroup(b) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void metadirective_variant() {
#pragma omp metadirective when(user={condition(1)}: taskloop nogroup(false)) otherwise(taskloop) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}

template<class T> void dependent(T value) {
#pragma omp taskloop nogroup(value) // cg-error {{cannot compile this OpenMP 'nogroup' clause with an argument yet}}
  for (int i = 0; i < 4; ++i) {}
}
void instantiate() { dependent(1); }
#endif

// BARE-LABEL: define {{.*}} @bare(
// BARE-NOT: call void @__kmpc_taskgroup(
// BARE: ret void
extern "C" void bare() {
#pragma omp taskloop nogroup
  for (int i = 0; i < 4; ++i) {}
}

// BARE-LABEL: define {{.*}} @absent(
// BARE: call void @__kmpc_taskgroup(
// BARE: call void @__kmpc_end_taskgroup(
extern "C" void absent() {
#pragma omp taskloop
  for (int i = 0; i < 4; ++i) {}
}
#endif
