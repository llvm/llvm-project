// RUN: %clang_cc1 -O2 -emit-llvm %s -o - | FileCheck %s

// CHECK-LABEL: @foo(
// CHECK: call {{.*}}i32 @bar(i32 {{.*}}%b, i32 {{.*}}%a)
// CHECK: define internal {{.*}}i32 @bar(

static int bar(int x, int y) __attribute__((noinline));

static int bar(int x, int y)  
{
 return x + y;
}

int foo(int a, int b) {
 return  bar(b, a);
}

