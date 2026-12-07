// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-arm-cir.ll
// RUN: FileCheck --input-file=%t-arm-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t-arm.ll
// RUN: FileCheck --input-file=%t-arm.ll --check-prefix=LLVM %s

namespace std {
struct type_info {
  virtual ~type_info();
};
} // namespace std

struct V {
  virtual void v();
  virtual ~V();
  int x;
};
struct A : virtual V {
  void v() override;
  ~A() override;
};
struct B {
  virtual int g(int);
  virtual ~B();
};
struct C : A, B {
  int g(int) override;
};

// LLVM-LABEL: define {{.*}} @_Z5callvP1A(
// LLVM:         [[FN:%.*]] = call ptr @llvm.load.relative.i32(ptr %{{.*}}, i32 0)
// LLVM:         call void [[FN]](
// CIR-LABEL: cir.func {{.*}}@_Z5callvP1A(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         cir.vtable.get_virtual_fn %[[VPTR]][0]
void callv(A *a) { a->v(); }

// LLVM-LABEL: define {{.*}} @_Z5callgP1B(
// LLVM:         [[FN:%.*]] = call ptr @llvm.load.relative.i32(ptr %{{.*}}, i32 0)
// LLVM:         call {{.*}}i32 [[FN]](
// CIR-LABEL: cir.func {{.*}}@_Z5callgP1B(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         cir.vtable.get_virtual_fn %[[VPTR]][0]
int callg(B *b) { return b->g(2); }

// C overrides g, which is a virtual function of its secondary base, and is
// found in the vtable of C itself. It follows A's functions and the
// secondary base's header, so it is not the first entry.
// LLVM-LABEL: define {{.*}} @_Z6callgcP1C(
// LLVM:         [[FN:%.*]] = call ptr @llvm.load.relative.i32(ptr %{{.*}}, i32 12)
// LLVM:         call {{.*}}i32 [[FN]](
// CIR-LABEL: cir.func {{.*}}@_Z6callgcP1C(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         cir.vtable.get_virtual_fn %[[VPTR]][3]
int callgc(C *c) { return c->g(2); }

// Deleting through the virtual destructor is the second function of the
// vtable, as the complete object destructor is the first.
// LLVM-LABEL: define {{.*}} @_Z3delP1B(
// LLVM:         [[FN:%.*]] = call ptr @llvm.load.relative.i32(ptr %{{.*}}, i32 8)
// LLVM:         call void [[FN]](
// CIR-LABEL: cir.func {{.*}}@_Z3delP1B(
// CIR:         cir.if
// CIR:           %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:           cir.vtable.get_virtual_fn %[[VPTR]][2]
void del(B *b) { delete b; }

// A qualified call is not virtual.
// LLVM-LABEL: define {{.*}} @_Z4qualR1A(
// LLVM-NOT:     llvm.load.relative
// LLVM:         call void @_ZN1A1vEv(
// CIR-LABEL: cir.func {{.*}}@_Z4qualR1A(
// CIR-NOT:     cir.vtable
// CIR:         cir.call @_ZN1A1vEv(
void qual(A &a) { a.A::v(); }

// The virtual base offset is 12 bytes before the address point: it follows
// the vcall offsets and precedes the offset-to-top and the RTTI.
// LLVM-LABEL: define {{.*}} @_Z2vbP1A(
// LLVM:         [[PTR:%.*]] = getelementptr{{( inbounds)?}}{{( nuw)?}} i8, ptr %{{.*}}, i64 -12
// LLVM:         load i32, ptr [[PTR]]
// CIR-LABEL: cir.func {{.*}}@_Z2vbP1A(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         cir.vtable.get_offset %[[VPTR]][-3] : !cir.vptr -> !s64i
int vb(A *a) { return a->x; }

// A pointer to a virtual member function holds the offset of its entry, which
// is added to the vtable with a relative load as well.
int (B::*pm)(int) = &B::g;
// LLVM-LABEL: define {{.*}} @_Z6callpmP1B(
// LLVM:         call ptr @llvm.load.relative.i64(ptr %{{.*}}, i64 %{{.*}})
// LLVM:         call {{.*}}i32 %{{.*}}(ptr {{.*}}, i32 {{.*}}3)
// CIR-LABEL: cir.func {{.*}}@_Z6callpmP1B(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         cir.vtable.get_virtual_fn_by_offset %[[VPTR]][%{{.*}} : !s64i]
int callpm(B *b) { return (b->*pm)(3); }

// The type_info of the dynamic type is the RTTI, 4 bytes before the address
// point, which is relative to the vtable as well.
// LLVM-LABEL: define {{.*}} @_Z1tP1B(
// LLVM:         call ptr @llvm.load.relative.i32(ptr %{{.*}}, i32 -4)
// CIR-LABEL: cir.func {{.*}}@_Z1tP1B(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         cir.vtable.get_entry %[[VPTR]][-1]
const std::type_info &t(B *b) { return typeid(*b); }

// The offset-to-top is 8 bytes before the address point.
// LLVM-LABEL: define {{.*}} @_Z4mostP1B(
// LLVM:         [[PTR:%.*]] = getelementptr{{( inbounds)?}} {{i8|i32}}, ptr %{{.*}}, {{i64 -8|i32 -2}}
// LLVM:         load i32, ptr [[PTR]]
// CIR-LABEL: cir.func {{.*}}@_Z4mostP1B(
// CIR:         %[[VPTR:.*]] = cir.load {{.*}} : !cir.ptr<!cir.vptr>, !cir.vptr
// CIR:         cir.vtable.get_offset inbounds %[[VPTR]][-2] : !cir.vptr -> !s64i
void *most(B *b) { return dynamic_cast<void *>(b); }

// LLVM-LABEL: define {{.*}} @_Z2dcP1B(
// LLVM:         call ptr @__dynamic_cast(ptr %{{.*}}, ptr @_ZTI1B, ptr @_ZTI1C, i64 8)
// CIR-LABEL: cir.func {{.*}}@_Z2dcP1B(
// CIR:         cir.call @__dynamic_cast(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}})
C *dc(B *b) { return dynamic_cast<C *>(b); }
