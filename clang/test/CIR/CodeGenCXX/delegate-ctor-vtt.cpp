// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

struct Base {
  int x;
  Base(int v);
};

struct Derived : virtual Base {
  int y;
  Derived() : Derived(42, 7) {}
  Derived(int a, int b) : Base(a), y(b) {}
};

// Complete constructor C1 delegates directly to C1 without a VTT parameter.
// CIR-LABEL: cir.func {{.*}} @_ZN7DerivedC1Ev(
// CIR-SAME: %[[THIS1:.+]]: !cir.ptr<!rec_Derived> {{.*}})
// CIR:         %[[C42_1:.+]] = cir.const #cir.int<42> : !s32i
// CIR:         %[[C7_1:.+]] = cir.const #cir.int<7> : !s32i
// CIR:         cir.call @_ZN7DerivedC1Eii(%{{.+}}, %[[C42_1]], %[[C7_1]])

// LLVM-LABEL: define linkonce_odr void @_ZN7DerivedC1Ev(
// LLVM-SAME: ptr {{.*}} %{{.+}})
// LLVM:         call void @_ZN7DerivedC1Eii(ptr {{.*}} %{{.+}}, i32 noundef 42, i32 noundef 7)

// Base constructor C2 receives the VTT parameter and forwards it to the target
// C2 constructor.
// CIR-LABEL: cir.func {{.*}} @_ZN7DerivedC2Ev(
// CIR-SAME: %[[THIS:.+]]: !cir.ptr<!rec_Derived> {{.*}}, %[[VTT:.+]]: !cir.ptr<!cir.ptr<!void>> {{.*}})
// CIR:         %[[THIS_ADDR:.+]] = cir.alloca "this" align(8) init : !cir.ptr<!cir.ptr<!rec_Derived>>
// CIR:         %[[VTT_ADDR:.+]] = cir.alloca "vtt" align(8) init : !cir.ptr<!cir.ptr<!cir.ptr<!void>>>
// CIR:         cir.store %[[THIS]], %[[THIS_ADDR]]
// CIR:         cir.store %[[VTT]], %[[VTT_ADDR]]
// CIR:         %[[THIS_VAL:.+]] = cir.load %[[THIS_ADDR]]
// CIR:         %[[VTT_VAL:.+]] = cir.load align(8) %[[VTT_ADDR]]
// CIR:         %[[C42:.+]] = cir.const #cir.int<42> : !s32i
// CIR:         %[[C7:.+]] = cir.const #cir.int<7> : !s32i
// CIR:         cir.call @_ZN7DerivedC2Eii(%[[THIS_VAL]], %[[VTT_VAL]], %[[C42]], %[[C7]])

// LLVM-LABEL: define linkonce_odr void @_ZN7DerivedC2Ev(
// LLVM-SAME: ptr {{.*}} %{{.+}}, ptr {{.*}} %{{.+}})
// LLVM:         %[[THIS_VAL:.+]] = load ptr, ptr %{{.+}}
// LLVM:         %[[VTT_VAL:.+]] = load ptr, ptr %{{.+}}
// LLVM:         call void @_ZN7DerivedC2Eii(ptr {{.*}} %[[THIS_VAL]], ptr {{.*}} %[[VTT_VAL]], i32 noundef 42, i32 noundef 7)

struct Further : virtual Derived {
  Further() : Further(1) {}
  Further(int z) : Base(z), Derived() {}
};

void instantiate() {
  Derived d;
  Further f;
}
