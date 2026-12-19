// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o - | FileCheck %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,X86
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,X86
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=LLVM

typedef long __attribute__((preserve_none)) step_fn(long);

__attribute__((preserve_none)) long step(long value) {
  return value + 1;
}
// CIR-LABEL: cir.func {{.*}}@step(
// CIR-SAME: cc(preserve_none)
// LLVM-LABEL: define {{.*}}preserve_nonecc i64 @step(

long call_direct(long value) {
  return step(value);
}
// CIR-LABEL: cir.func {{.*}}@call_direct(
// CIR: cir.call @step({{.*}}) cc(preserve_none)
// LLVM-LABEL: define {{.*}}i64 @call_direct(
// LLVM: call preserve_nonecc i64 @step(

long call_indirect(step_fn *fn, long value) {
  return fn(value);
}
// CIR-LABEL: cir.func {{.*}}@call_indirect(
// CIR: cir.call %{{.*}}({{.*}}) cc(preserve_none)
// LLVM-LABEL: define {{.*}}i64 @call_indirect(
// LLVM: call preserve_nonecc i64 %{{.*}}(

__attribute__((preserve_none)) long tail_step(long value) {
  [[clang::musttail]] return step(value);
}
// CIR-LABEL: cir.func {{.*}}@tail_step(
// CIR-SAME: cc(preserve_none)
// CIR: cir.call @step({{.*}}) cc(preserve_none){{.*}}musttail
// LLVM-LABEL: define {{.*}}preserve_nonecc i64 @tail_step(
// LLVM: musttail call preserve_nonecc i64 @step(

#ifdef __x86_64__
struct pair {
  long first;
  long second;
};

typedef long __attribute__((preserve_none)) pair_fn(long, long, long, long,
                                                    long, long, struct pair);

// The ordinary SysV classification copies this aggregate onto the stack after
// six integer arguments, even though preserve_none has more argument registers.
__attribute__((preserve_none)) long read_pair(long a, long b, long c, long d,
                                             long e, long f, struct pair p) {
  return a + f + p.second;
}
// X86-LABEL: define {{.*}}preserve_nonecc i64 @read_pair(
// X86-SAME: byval(%struct.pair)

long call_pair(pair_fn *fn, struct pair p) {
  return fn(1, 2, 3, 4, 5, 6, p);
}
// X86-LABEL: define {{.*}}i64 @call_pair(
// X86: call preserve_nonecc i64 %{{.*}}({{.*}}byval(%struct.pair)
#endif

struct incomplete;
struct incomplete __attribute__((preserve_none))
incomplete_fn(struct incomplete);

void *address_of_incomplete_fn(void) { return (void *)incomplete_fn; }
// CIR-LABEL: cir.func {{.*}}@address_of_incomplete_fn(
// CIR: cir.get_global @incomplete_fn
// CIR: cir.func private @incomplete_fn(!rec_incomplete) -> !rec_incomplete cc(preserve_none)
// LLVM-LABEL: define {{.*}}ptr @address_of_incomplete_fn(
// LLVM: ret ptr @incomplete_fn
