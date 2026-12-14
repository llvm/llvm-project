// RUN: %clang_cc1 -fopenacc -triple x86_64-linux-gnu -emit-cir -fclangir %s -o - | FileCheck %s

void vla_1d(int n) {
  // CHECK: cir.func{{.*}} @vla_1d
  double x[n];
  // CHECK: %[[X:.*]] = cir.alloca "x" {{.*}} size(%[[SZ:.*]]) : !cir.ptr<!cir.double>
#pragma acc data copy(x)
  ;
  // CHECK: %[[B:.*]] = acc.bounds lowerbound(%{{.*}} : i64) extent(%{{.*}} : i64) stride(%{{.*}} : i64) startIdx(%{{.*}} : i64)
  // CHECK: acc.copyin varPtr(%[[X]] : !cir.ptr<!cir.double>) bounds(%[[B]]) dataClause(acc_copy) name("x")
}

void vla_2d(int n) {
  // CHECK: cir.func{{.*}} @vla_2d
  float y[n][5];
  // CHECK: %[[Y:.*]] = cir.alloca "y" {{.*}} size(%[[N:.*]]) : !cir.ptr<!cir.array<!cir.float x 5>>
#pragma acc data copyin(y)
  ;
  // CHECK: %[[B2:.*]] = acc.bounds lowerbound(%{{.*}} : i64) extent(%{{.*}} : i64)
  // CHECK: acc.copyin varPtr(%[[Y]] : !cir.ptr<!cir.array<!cir.float x 5>>) bounds(%[[B2]]) {{.*}}name("y")
}

void vla_2d_variable(int n, int m) {
  // CHECK: cir.func{{.*}} @vla_2d_variable
  float z[n][m];
  // CHECK: %[[Z:.*]] = cir.alloca "z" {{.*}} size(%[[N:.*]]) : !cir.ptr<!cir.float>
#pragma acc data copyout(z)
  ;
  // CHECK: cir.mul nuw
  // CHECK: %[[B3:.*]] = acc.bounds lowerbound(%{{.*}} : i64) extent(%{{.*}} : i64) stride(%c1_i64 : i64)
  // CHECK: acc.create varPtr(%[[Z]] : !cir.ptr<!cir.float>) bounds(%[[B3]]) dataClause(acc_copyout) name("z")
}
