// RUN: %clang_cc1 -no-enable-noundef-analysis -triple powerpc-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -no-enable-noundef-analysis -triple powerpcle-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s

#define SWIFTCALL __attribute__((swiftcall))
#define CONTEXT __attribute__((swift_context))
#define ERROR __attribute__((swift_error_result))

typedef struct { int a, b, c, d; } four_ints;
typedef struct { int a, b, c, d, e; } five_ints;
typedef struct { long long a; double b; } mixed;

// Up to four registers are passed and returned directly.
// CHECK-LABEL: define {{.*}}swiftcc { i32, i32, i32, i32 } @direct(i32 %0, i32 %1, i32 %2, i32 %3)
SWIFTCALL four_ints direct(four_ints x) { return x; }

// CHECK-LABEL: define {{.*}}swiftcc { i64, double } @direct_mixed(i64 %0, double %1)
SWIFTCALL mixed direct_mixed(mixed x) { return x; }

// Anything larger is passed and returned indirectly.
// CHECK-LABEL: define {{.*}}swiftcc void @indirect(ptr {{.*}}sret(%struct.five_ints) {{.*}}, ptr {{.*}})
SWIFTCALL five_ints indirect(five_ints x) { return x; }

// CHECK-LABEL: define {{.*}}swiftcc void @context_error(i32 %x, ptr swiftself %self, ptr swifterror %{{.*}})
SWIFTCALL void context_error(int x, CONTEXT void *self, ERROR void **error) {
  *error = self;
}

// CHECK-LABEL: define {{.*}}void @caller(
// CHECK: call swiftcc { i32, i32, i32, i32 } @direct(i32 {{.*}}, i32 {{.*}}, i32 {{.*}}, i32 {{.*}})
// CHECK: call swiftcc void @context_error(i32 1, ptr swiftself {{.*}}, ptr swifterror {{.*}})
void caller(four_ints *x, void *self) {
  void *error = 0;
  *x = direct(*x);
  context_error(1, self, &error);
}
