// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s

// The sret type of a swift_indirect_result parameter. LLVM takes its size as
// the size of the object the argument points to.

#define SWIFTCALL __attribute__((swiftcall))
#define OUT __attribute__((swift_indirect_result))

struct big { long a, b, c, d; };
struct incomplete;

// CHECK-LABEL: define {{.*}} void @struct_result(ptr noalias noundef sret(ptr) align 8 dereferenceable(32) %out)
SWIFTCALL void struct_result(OUT struct big *out) {}

// CHECK-LABEL: define {{.*}} void @int_result(ptr noalias noundef sret(ptr) align 4 dereferenceable(4) %out)
SWIFTCALL void int_result(OUT int *out) {}

// CHECK-LABEL: define {{.*}} void @void_result(ptr noalias noundef sret(ptr) %out)
SWIFTCALL void void_result(OUT void *out) {}

// CHECK-LABEL: define {{.*}} void @incomplete_result(ptr noalias noundef sret(ptr) %out)
SWIFTCALL void incomplete_result(OUT struct incomplete *out) {}

// CHECK-LABEL: define {{.*}} void @incomplete_array_result(ptr noalias noundef sret(ptr) %out)
SWIFTCALL void incomplete_array_result(OUT int (*out)[]) {}

// CHECK-LABEL: define {{.*}} void @call_struct_result(
// CHECK: call swiftcc void @struct_result(ptr noalias noundef sret(ptr) align 8 dereferenceable(32) %{{.*}})
void call_struct_result(struct big *b) { struct_result(b); }

// CHECK-LABEL: define {{.*}} void @call_void_result(
// CHECK: call swiftcc void @void_result(ptr noalias noundef sret(ptr) %{{.*}})
void call_void_result(void *p) { void_result(p); }
