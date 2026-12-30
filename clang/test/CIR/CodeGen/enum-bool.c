// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -ffixed-point -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c23 -ffixed-point -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM,CIRLLVM --input-file=%t-cir.ll %s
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

// Decrement of a bool-like value toggles it: 0 - 1 converts to true.

enum E dec(enum E e) { return --e; }
// CIR-LABEL: cir.func {{.*}} @dec(
// CIR:         cir.not
// CIRLLVM-LABEL: define {{.*}} @dec(
// CIRLLVM:         xor i1

enum E pdec(enum E e) { return e--; }
// CIR-LABEL: cir.func {{.*}} @pdec(
// CIR:         cir.not

_Bool bdec(_Bool b) { return b--; }
// CIR-LABEL: cir.func {{.*}} @bdec(
// CIR:         cir.not

void adec(_Atomic(enum E) *p) { --*p; }
// CIR-LABEL: cir.func {{.*}} @adec(
// CIR:         cir.atomic.fetch xor
// CIRLLVM-LABEL: define {{.*}} @adec(
// CIRLLVM:         atomicrmw xor

enum E adecuse(_Atomic(enum E) *p) { return --*p; }
// CIR-LABEL: cir.func {{.*}} @adecuse(
// CIR:         %[[PTR:.*]] = cir.load deref align(8) {{.*}} : !cir.ptr<!cir.ptr<!cir.bool>>, !cir.ptr<!cir.bool>
// CIR:         %[[ONE:.*]] = cir.const #cir.int<1> : !u8i
// CIR:         %[[INT_PTR:.*]] = cir.cast bitcast %[[PTR]] : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR:         %[[FETCH:.*]] = cir.atomic.fetch xor seq_cst syncscope(system) fetch_first %[[INT_PTR]], %[[ONE]] align(1) : (!cir.ptr<!u8i>, !u8i) -> !u8i
// CIR:         %[[OLD:.*]] = cir.cast int_to_bool %[[FETCH]] : !u8i -> !cir.bool
// CIR:         %[[NEW:.*]] = cir.not %[[OLD]] : !cir.bool
// CIR:         cir.store %[[NEW]], %[[SLOT:.*]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR:         %[[RET:.*]] = cir.load %[[SLOT]] : !cir.ptr<!cir.bool>, !cir.bool
// CIR:         cir.return %[[RET]] : !cir.bool
// CIRLLVM-LABEL: define {{.*}} @adecuse(
// CIRLLVM:         %[[PTR:.*]] = load ptr, ptr {{.*}}, align 8
// CIRLLVM:         %[[FETCH:.*]] = atomicrmw xor ptr %[[PTR]], i8 1 seq_cst, align 1
// CIRLLVM:         %[[OLD:.*]] = icmp ne i8 %[[FETCH]], 0
// CIRLLVM:         %[[NEW:.*]] = xor i1 %[[OLD]], true
// CIRLLVM:         ret i1 %[[NEW]]

enum E adecpost(_Atomic(enum E) *p) { return (*p)--; }
// CIR-LABEL: cir.func {{.*}} @adecpost(
// CIR:         %[[PTR:.*]] = cir.load deref align(8) {{.*}} : !cir.ptr<!cir.ptr<!cir.bool>>, !cir.ptr<!cir.bool>
// CIR:         %[[ONE:.*]] = cir.const #cir.int<1> : !u8i
// CIR:         %[[INT_PTR:.*]] = cir.cast bitcast %[[PTR]] : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR:         %[[FETCH:.*]] = cir.atomic.fetch xor seq_cst syncscope(system) fetch_first %[[INT_PTR]], %[[ONE]] align(1) : (!cir.ptr<!u8i>, !u8i) -> !u8i
// CIR:         %[[OLD:.*]] = cir.cast int_to_bool %[[FETCH]] : !u8i -> !cir.bool
// CIR:         cir.store %[[OLD]], %[[SLOT:.*]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR:         %[[RET:.*]] = cir.load %[[SLOT]] : !cir.ptr<!cir.bool>, !cir.bool
// CIR:         cir.return %[[RET]] : !cir.bool
// CIRLLVM-LABEL: define {{.*}} @adecpost(
// CIRLLVM:         %[[PTR:.*]] = load ptr, ptr {{.*}}, align 8
// CIRLLVM:         %[[FETCH:.*]] = atomicrmw xor ptr %[[PTR]], i8 1 seq_cst, align 1
// CIRLLVM:         %[[OLD:.*]] = icmp ne i8 %[[FETCH]], 0
// CIRLLVM:         ret i1 %[[OLD]]

_Bool bpost(_Atomic(_Bool) *p) { return (*p)--; }
// CIR-LABEL: cir.func {{.*}} @bpost(
// CIR:         %[[PTR:.*]] = cir.load deref align(8) {{.*}} : !cir.ptr<!cir.ptr<!cir.bool>>, !cir.ptr<!cir.bool>
// CIR:         %[[ONE:.*]] = cir.const #cir.int<1> : !u8i
// CIR:         %[[INT_PTR:.*]] = cir.cast bitcast %[[PTR]] : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR:         %[[FETCH:.*]] = cir.atomic.fetch xor seq_cst syncscope(system) fetch_first %[[INT_PTR]], %[[ONE]] align(1) : (!cir.ptr<!u8i>, !u8i) -> !u8i
// CIR:         %[[OLD:.*]] = cir.cast int_to_bool %[[FETCH]] : !u8i -> !cir.bool
// CIR:         cir.store %[[OLD]], %[[SLOT:.*]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR:         %[[RET:.*]] = cir.load %[[SLOT]] : !cir.ptr<!cir.bool>, !cir.bool
// CIR:         cir.return %[[RET]] : !cir.bool
// CIRLLVM-LABEL: define {{.*}} @bpost(
// CIRLLVM:         %[[PTR:.*]] = load ptr, ptr {{.*}}, align 8
// CIRLLVM:         %[[FETCH:.*]] = atomicrmw xor ptr %[[PTR]], i8 1 seq_cst, align 1
// CIRLLVM:         %[[OLD:.*]] = icmp ne i8 %[[FETCH]], 0
// CIRLLVM:         ret i1 %[[OLD]]

_Bool bpre(_Atomic(_Bool) *p) { return --*p; }
// CIR-LABEL: cir.func {{.*}} @bpre(
// CIR:         %[[PTR:.*]] = cir.load deref align(8) {{.*}} : !cir.ptr<!cir.ptr<!cir.bool>>, !cir.ptr<!cir.bool>
// CIR:         %[[ONE:.*]] = cir.const #cir.int<1> : !u8i
// CIR:         %[[INT_PTR:.*]] = cir.cast bitcast %[[PTR]] : !cir.ptr<!cir.bool> -> !cir.ptr<!u8i>
// CIR:         %[[FETCH:.*]] = cir.atomic.fetch xor seq_cst syncscope(system) fetch_first %[[INT_PTR]], %[[ONE]] align(1) : (!cir.ptr<!u8i>, !u8i) -> !u8i
// CIR:         %[[OLD:.*]] = cir.cast int_to_bool %[[FETCH]] : !u8i -> !cir.bool
// CIR:         %[[NEW:.*]] = cir.not %[[OLD]] : !cir.bool
// CIR:         cir.store %[[NEW]], %[[SLOT:.*]] : !cir.bool, !cir.ptr<!cir.bool>
// CIR:         %[[RET:.*]] = cir.load %[[SLOT]] : !cir.ptr<!cir.bool>, !cir.bool
// CIR:         cir.return %[[RET]] : !cir.bool
// CIRLLVM-LABEL: define {{.*}} @bpre(
// CIRLLVM:         %[[PTR:.*]] = load ptr, ptr {{.*}}, align 8
// CIRLLVM:         %[[FETCH:.*]] = atomicrmw xor ptr %[[PTR]], i8 1 seq_cst, align 1
// CIRLLVM:         %[[OLD:.*]] = icmp ne i8 %[[FETCH]], 0
// CIRLLVM:         %[[NEW:.*]] = xor i1 %[[OLD]], true
// CIRLLVM:         ret i1 %[[NEW]]

// Compound assignment from a complex value compares both components.

void cadd(enum E e) { e += 0.0 + 1.0i; }
// CIR-LABEL: cir.func {{.*}} @cadd(
// CIR-COUNT-2: cir.cast float_to_bool
// CIR:         cir.select
// CIRLLVM-LABEL: define {{.*}} @cadd(
// CIRLLVM-COUNT-2: fcmp une double
// CIRLLVM:         or i1

// A bool-like LHS is promoted to the integer complex element type.

enum E ci(enum E e, int _Complex x) { e += x; return e; }
// CIR-LABEL: cir.func {{.*}} @ci(
// CIR:         cir.cast bool_to_int

// A non-bool scalar LHS is converted to the complex element type before the
// scalar-to-complex cast, which the cast kinds require.

void intlhs(int i) { i += 1.0 + 2.0i; }
// CIR-LABEL: cir.func {{.*}} @intlhs(
// CIR:         cir.cast int_to_float
