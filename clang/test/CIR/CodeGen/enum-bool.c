// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -ffixed-point -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -ffixed-point -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -ffixed-point -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// C23 6.7.3.3p16: conversion to an enumeration with a fixed bool underlying
// type has the semantics of conversion to bool. Mirrors the cases in
// clang/test/CodeGen/enum-bool.c, restricted to what CIR can lower today.

enum E : bool { Zero, One };

enum E a(int x) { return (enum E)x; }
// CIR-LABEL: cir.func {{.*}} @a(
// CIR:         cir.cast int_to_bool
// LLVM-LABEL: define {{.*}} @a(
// LLVM:         icmp ne i32

enum E b(int x) { return x; }
// CIR-LABEL: cir.func {{.*}} @b(
// CIR:         cir.cast int_to_bool
// LLVM-LABEL: define {{.*}} @b(
// LLVM:         icmp ne i32

enum E c(double x) { return (enum E)x; }
// CIR-LABEL: cir.func {{.*}} @c(
// CIR:         cir.cast float_to_bool
// LLVM-LABEL: define {{.*}} @c(
// LLVM:         fcmp une double

enum E d(double x) { enum E e = x; return e; }
// CIR-LABEL: cir.func {{.*}} @d(
// CIR:         cir.cast float_to_bool
// LLVM-LABEL: define {{.*}} @d(
// LLVM:         fcmp une double

enum E f(long long x) { enum E e; e = x; return e; }
// CIR-LABEL: cir.func {{.*}} @f(
// CIR:         cir.cast int_to_bool
// LLVM-LABEL: define {{.*}} @f(
// LLVM:         icmp ne i64

enum E g(double _Complex x) { return (enum E)x; }
// CIR-LABEL: cir.func {{.*}} @g(
// CIR-COUNT-2: cir.cast float_to_bool
// CIR:         cir.const #true
// LLVM-LABEL: define {{.*}} @g(
// LLVM-COUNT-2: fcmp une double

enum E h(enum E e, int x) { e += x; return e; }
// CIR-LABEL: cir.func {{.*}} @h(
// CIR:         cir.cast int_to_bool
// LLVM-LABEL: define {{.*}} @h(
// LLVM:         icmp ne i32

enum E i(enum E e, double x) { e += x; return e; }
// CIR-LABEL: cir.func {{.*}} @i(
// CIR:         cir.cast float_to_bool
// LLVM-LABEL: define {{.*}} @i(
// LLVM:         fcmp une double

enum E k(enum E e, _Accum x) { e += x; return e; }
// CIR-LABEL: cir.func {{.*}} @k(
// CIR:         cir.cast int_to_bool %{{.*}} : !s32i -> !cir.bool
// LLVM-LABEL: define {{.*}} @k(
// LLVM:         icmp ne i32

enum E l(enum E e) { return ++e; }
// CIR-LABEL: cir.func {{.*}} @l(
// CIR:         cir.const #true
// LLVM-LABEL: define {{.*}} @l(
// LLVM:         store i8 1

enum E m(enum E e) { e++; return e; }
// CIR-LABEL: cir.func {{.*}} @m(
// CIR:         cir.const #true
// LLVM-LABEL: define {{.*}} @m(
// LLVM:         store i8 1

void o(_Atomic(enum E) *p) { ++*p; }
// CIR-LABEL: cir.func {{.*}} @o(
// CIR:         cir.store {{.*}}atomic(seq_cst)
// LLVM-LABEL: define {{.*}} void @o(
// LLVM:         store atomic i8 1, ptr %{{.*}} seq_cst

void *p(enum E e) { return (void *)e; }
// CIR-LABEL: cir.func {{.*}} @p(
// CIR:         cir.cast bool_to_int %{{.*}} : !cir.bool -> !u64i
// LLVM-LABEL: define {{.*}} ptr @p(
// LLVM:         zext i1

enum E r(_Accum x) { return (enum E)x; }
// CIR-LABEL: cir.func {{.*}} @r(
// CIR:         cir.cast int_to_bool %{{.*}} : !s32i -> !cir.bool
// LLVM-LABEL: define {{.*}} @r(
// LLVM:         icmp ne i32
