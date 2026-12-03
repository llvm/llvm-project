// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

using I = int;

int get_val();
int *get_ptr();

void test_pseudo_dtor_arrow(int *p) {
  p->~I();
}

// CIR-LABEL: cir.func {{.*}} @_Z22test_pseudo_dtor_arrowPi
// CIR:         %{{.+}} = cir.load{{.*}} %{{.+}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR-NEXT:    cir.return

// LLVM-LABEL: define dso_local void @_Z22test_pseudo_dtor_arrowPi
// LLVM:         %{{.+}} = load ptr, ptr %{{.+}}, align 8
// LLVM-NEXT:    ret void

void test_pseudo_dtor_side_effect() {
  get_val().~I();
  get_ptr()->~I();
}

// CIR-LABEL: cir.func {{.*}} @_Z28test_pseudo_dtor_side_effectv
// CIR:         %{{.+}} = cir.call @_Z7get_valv() : () -> (!s32i {llvm.noundef})
// CIR:         %{{.+}} = cir.call @_Z7get_ptrv() : () -> (!cir.ptr<!s32i> {llvm.noundef})
// CIR-NEXT:    cir.return

// LLVM-LABEL: define dso_local void @_Z28test_pseudo_dtor_side_effectv
// LLVM:         %{{.+}} = call {{.*}}i32 @_Z7get_valv()
// LLVM-NEXT:    %{{.+}} = call {{.*}}ptr @_Z7get_ptrv()
// LLVM-NEXT:    ret void

template <typename T>
void destroy_template(T *p) {
  p->~T();
}

template void destroy_template<int>(int *);

// CIR-LABEL: cir.func {{.*}} @_Z16destroy_templateIiEvPT_
// CIR:         %{{.+}} = cir.load{{.*}} %{{.+}} : !cir.ptr<!cir.ptr<!s32i>>, !cir.ptr<!s32i>
// CIR-NEXT:    cir.return

// LLVM-LABEL: define {{.*}}void @_Z16destroy_templateIiEvPT_
// LLVM:         %{{.+}} = load ptr, ptr %{{.+}}, align 8
// LLVM-NEXT:    ret void
