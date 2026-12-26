// RUN: %clang_cc1 -triple armv7-apple-darwin9 -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple arm64_32-apple-watchos -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-apple-darwin10 -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple arm64-apple-ios9 -emit-llvm -o - %s | FileCheck %s

// The 'sret' type of a swift_indirect_result parameter is the type it points
// to, or %swift.opaque if that type has no known size.

#define SWIFTCALL __attribute__((swiftcall))
#define OUT __attribute__((swift_indirect_result))

typedef struct { long a, b, c; } big;
struct incomplete;

SWIFTCALL void out_struct(OUT big *out) {
  out->a = 1;
  out->b = 2;
  out->c = 3;
}
// CHECK-LABEL: define {{.*}}void @out_struct(ptr noalias noundef sret(%struct.big) align {{4|8}} dereferenceable({{12|24}}) %out)

SWIFTCALL void out_int(OUT int *out) {}
// CHECK-LABEL: define {{.*}}void @out_int(ptr noalias noundef sret(i32) align 4 dereferenceable(4) %out)

SWIFTCALL void out_void(OUT void *out) {}
// CHECK-LABEL: define {{.*}}void @out_void(ptr noalias noundef sret(%swift.opaque) %out)

SWIFTCALL void out_incomplete(OUT struct incomplete *out) {}
// CHECK-LABEL: define {{.*}}void @out_incomplete(ptr noalias noundef sret(%swift.opaque) %out)

SWIFTCALL void out_decl(OUT big *out);
void call_out_decl(void) {
  big b;
  out_decl(&b);
}
// CHECK-LABEL: define {{.*}}void @call_out_decl()
// CHECK: call swiftcc void @out_decl(ptr noalias noundef sret(%struct.big) align {{4|8}} dereferenceable({{12|24}}) %b)
