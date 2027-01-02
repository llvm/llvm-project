// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s

// The sret type of a swift_indirect_result parameter is the in-memory type of
// the result, or an opaque type if the result has no known size.

#define SWIFTCALL __attribute__((swiftcall))
#define OUT __attribute__((swift_indirect_result))

struct big { long a, b, c, d; };
struct empty {};
struct incomplete;

// CHECK-DAG: %struct.big = type { i64, i64, i64, i64 }
// CHECK-DAG: %struct.empty = type {}
// CHECK-DAG: %swift.opaque = type opaque

// CHECK-LABEL: define {{.*}} void @struct_result(ptr noalias noundef sret(%struct.big) align 8 dereferenceable(32) %out)
SWIFTCALL void struct_result(OUT struct big *out) {}

// CHECK-LABEL: define {{.*}} void @int_result(ptr noalias noundef sret(i32) align 4 dereferenceable(4) %out)
SWIFTCALL void int_result(OUT int *out) {}

// A complete empty struct has a known size, which is zero in C.
// CHECK-LABEL: define {{.*}} void @empty_result(ptr noalias noundef sret(%struct.empty) align 1 %out)
SWIFTCALL void empty_result(OUT struct empty *out) {}

// CHECK-LABEL: define {{.*}} void @void_result(ptr noalias noundef sret(%swift.opaque) %out)
SWIFTCALL void void_result(OUT void *out) {}

// CHECK-LABEL: define {{.*}} void @incomplete_result(ptr noalias noundef sret(%swift.opaque) %out)
SWIFTCALL void incomplete_result(OUT struct incomplete *out) {}

// CHECK-LABEL: define {{.*}} void @incomplete_array_result(ptr noalias noundef sret(%swift.opaque) %out)
SWIFTCALL void incomplete_array_result(OUT int (*out)[]) {}

// CHECK-LABEL: define {{.*}} void @call_struct_result(
// CHECK: call swiftcc void @struct_result(ptr noalias noundef sret(%struct.big) align 8 dereferenceable(32) %{{.*}})
void call_struct_result(struct big *b) { struct_result(b); }

// CHECK-LABEL: define {{.*}} void @call_void_result(
// CHECK: call swiftcc void @void_result(ptr noalias noundef sret(%swift.opaque) %{{.*}})
void call_void_result(void *p) { void_result(p); }
