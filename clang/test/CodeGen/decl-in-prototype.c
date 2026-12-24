// RUN: %clang_cc1 -triple i386-linux -debug-info-kind=limited -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple i386-linux -emit-llvm -o - %s | FileCheck %s

const int AA = 5;

// CHECK-LABEL: define{{.*}} i32 @f1
int f1(enum {AA,BB} E) {
    // CHECK: ret i32 1
    return BB;
}

// CHECK-LABEL: define{{.*}} i32 @f2
int f2(enum {AA=7,BB} E) {
    // CHECK: ret i32 7
    return AA;
}

// Check nested function declarators work.
int f(void (*g)(void), enum {AA,BB} h) {
    // CHECK: ret i32 0
    return AA;
}

// This used to crash with debug info enabled.
int pr31366(struct { enum { a = 1 } b; } c) {
  return a;
}

// GH165462: the nested tags hide the file-scope ones; this used to crash.
struct T {
  int a;
  int b;
  struct U {
    int c;
    struct V {
      int d;
      int e[4];
      int f;
    } v;
  } u;
};

// CHECK-LABEL: define{{.*}} void @gh165462(
// CHECK:       [[U:%.*]] = getelementptr inbounds nuw i8, ptr %{{.*}}, i32 8
// CHECK-NEXT:  [[V:%.*]] = getelementptr inbounds nuw i8, ptr [[U]], i32 4
// CHECK-NEXT:  [[E:%.*]] = getelementptr inbounds nuw i8, ptr [[V]], i32 4
// CHECK-NEXT:  [[IDX:%.*]] = getelementptr inbounds i8, ptr [[E]], i32 12
// CHECK-NEXT:  store i32 161, ptr [[IDX]]
// CHECK:       [[U1:%.*]] = getelementptr inbounds nuw i8, ptr %{{.*}}, i32 8
// CHECK-NEXT:  [[C:%.*]] = getelementptr inbounds nuw i8, ptr [[U1]], i32 0
// CHECK-NEXT:  store i32 %{{.*}}, ptr [[C]]
void gh165462(struct T {
  int a;
  int b;
  struct U {
    int c;
    struct V {
      int d;
      int e[4];
      int f;
    } v;
  } u;
} *t) {
  t->u.v.e[3] = 0xa1;
  t->u.c = t->a + t->b;
}
