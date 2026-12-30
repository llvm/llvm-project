// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -std=c11 -emit-llvm -disable-llvm-passes -o - %s | FileCheck %s

/* WG14 N1349: Yes
 * Parallel memory sequencing model proposal
 *
 * The paper adds the definition of "memory location" (C11 3.14) and the
 * multi-threaded memory model (5.1.2.4). The only part that is observable in
 * the front end is that an implementation must not introduce data races by
 * writing to a memory location other than the one being assigned to, e.g., a
 * store to one member must not overwrite an adjacent member that is a
 * separate memory location. The atomics library is covered by existing tests.
 */

// The example from C11 3.14 contains four memory locations: a, the pair b and
// c, d (separated from c by a zero-width bit-field), and e.ee (declared in a
// nested structure).
struct S {
  char a;
  int b : 5, c : 11, : 0, d : 8;
  struct { int ee : 8; } e;
};

// Each store must be a plain store (or a read-modify-write) that stays
// within the bytes of its own memory location. On this target, a is at byte
// 0, b and c at bytes 1-2, d at byte 4 and e.ee at byte 8.

// CHECK-LABEL: define {{.*}} @store_a(
// CHECK:         store i8 1, ptr %{{.*}}, align 4
void store_a(struct S *s) { s->a = 1; }

// CHECK-LABEL: define {{.*}} @store_b(
// CHECK:         [[P:%.+]] = getelementptr inbounds nuw i8, ptr %{{.*}}, i64 1
// CHECK-NEXT:    load i16, ptr [[P]]
// CHECK:         store i16 %{{.*}}, ptr [[P]]
void store_b(struct S *s) { s->b = 1; }

// CHECK-LABEL: define {{.*}} @store_c(
// CHECK:         [[P:%.+]] = getelementptr inbounds nuw i8, ptr %{{.*}}, i64 1
// CHECK-NEXT:    load i16, ptr [[P]]
// CHECK:         store i16 %{{.*}}, ptr [[P]]
void store_c(struct S *s) { s->c = 1; }

// CHECK-LABEL: define {{.*}} @store_d(
// CHECK:         [[P:%.+]] = getelementptr inbounds nuw i8, ptr %{{.*}}, i64 4
// CHECK-NOT:     load i
// CHECK:         store i8 1, ptr [[P]]
void store_d(struct S *s) { s->d = 1; }

// CHECK-LABEL: define {{.*}} @store_ee(
// CHECK:         [[P:%.+]] = getelementptr inbounds nuw i8, ptr %{{.*}}, i64 8
// CHECK-NOT:     load i
// CHECK:         store i8 1, ptr [[P]]
void store_ee(struct S *s) { s->e.ee = 1; }
