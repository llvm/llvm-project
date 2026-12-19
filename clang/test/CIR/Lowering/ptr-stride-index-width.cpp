// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -O1 -disable-llvm-passes -fno-clangir-mem2reg -emit-llvm %s -o - | FileCheck %s

const unsigned char *f(const unsigned char *p, int n) {
  const int k = -n;
  return p + k;
}

// CHECK-LABEL: define {{.*}} ptr @_Z1fPKhi(
// CHECK: [[N:%.*]] = load i32, ptr {{.*}}, align 4
// CHECK: [[NEG:%.*]] = sub nsw i32 0, [[N]]
// CHECK: store i32 [[NEG]], ptr {{.*}}, align 4
// CHECK: [[EXT:%.*]] = sext i32 [[NEG]] to i64
// CHECK: getelementptr inbounds i8, ptr {{.*}}, i64 [[EXT]]
