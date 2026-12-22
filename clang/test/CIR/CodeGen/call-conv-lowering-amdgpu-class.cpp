// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s

// A class is split into its fields, the same as a struct.

class Triple { public: int a, b, c; };

// CIR: !rec_Triple = !cir.struct<class "Triple" {data !s32i, data !s32i, data !s32i}>

void arg_class(Triple t) {}

// CIR: cir.func{{.*}} @_Z9arg_class6Triple(%{{[^:]+}}: !s32i loc{{.*}}, %{{[^:]+}}: !s32i loc{{.*}}, %{{[^:]+}}: !s32i loc{{.*}})

// LLVM: define dso_local void @_Z9arg_class6Triple(i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}})

void call_class(Triple *p) { arg_class(*p); }

// CIR: cir.func{{.*}} @_Z10call_classP6Triple(
// CIR:   cir.call @_Z9arg_class6Triple(%{{.*}}, %{{.*}}, %{{.*}}) {convergent} : (!s32i, !s32i, !s32i) -> ()

// LLVM: define dso_local void @_Z10call_classP6Triple(ptr noundef %{{.*}})
// LLVM:   call void @_Z9arg_class6Triple(i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}})
