// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=OGCG

unsigned long test_get_fpenv() {
  return __builtin_amdgcn_get_fpenv();
}

// CIR-LABEL: cir.func{{.*}} @_Z14test_get_fpenvv()
// CIR:         %{{.*}} = cir.llvm_intrinsic "get.fpenv" : () -> !u64i

// LLVM-LABEL: define{{.*}} i64 @_Z14test_get_fpenvv()
// LLVM:         %{{.*}} = call i64 @llvm.get.fpenv.i64()

// OGCG-LABEL: define{{.*}} i64 @_Z14test_get_fpenvv()
// OGCG:         %{{.*}} = call i64 @llvm.get.fpenv.i64()

void test_set_fpenv(unsigned long env) {
  __builtin_amdgcn_set_fpenv(env);
}

// CIR-LABEL: cir.func{{.*}} @_Z14test_set_fpenvm(
// CIR:         cir.llvm_intrinsic "set.fpenv"(%{{.*}}) : (!u64i) -> ()

// LLVM-LABEL: define{{.*}} void @_Z14test_set_fpenvm(
// LLVM:         call void @llvm.set.fpenv.i64(i64 %{{.*}})

// OGCG-LABEL: define{{.*}} void @_Z14test_set_fpenvm(
// OGCG:         call void @llvm.set.fpenv.i64(i64 %{{.*}})
