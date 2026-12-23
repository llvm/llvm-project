// RUN: %clang_cc1 -triple aarch64-pc-windows-msvc -emit-llvm -o - %s -fsanitize=object-size -fsanitize-trap=object-size | FileCheck %s --check-prefixes=CHECK,MSVC
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -emit-llvm -o - %s -fsanitize=object-size -fsanitize-trap=object-size | FileCheck %s --check-prefixes=CHECK,MSVC
// RUN: %clang_cc1 -triple aarch64-linux-gnu -emit-llvm -o - %s -fsanitize=object-size -fsanitize-trap=object-size | FileCheck %s --check-prefixes=CHECK,ITANIUM

// Under the Microsoft ABI, an empty base class has a non-virtual size of zero
// and can be placed at the very end of the object, where no storage remains.
// A pointer to such a base class subobject is not required to point to any
// storage, so there is nothing for the object-size check to verify, and the
// pointer must not be marked dereferenceable.
//
// Under the Itanium ABI, an empty base class always has a byte of storage.

struct E {
  E(int);
  void f();
};
struct B {
  void *p;
};
struct D : B, E {
  D();
};
struct F final {
  void f();
};
void use(E &);

// CHECK-LABEL: define {{.*}}@{{"\?\?0D@@QEAA@XZ"|_ZN1DC2Ev}}(
D::D() : E(1) {
  // MSVC-NOT:  call i64 @llvm.objectsize
  // MSVC:      %[[E:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 8
  // MSVC-NOT:  call i64 @llvm.objectsize
  // MSVC:      call {{.*}}@"??0E@@QEAA@H@Z"(ptr noundef nonnull align 1 %[[E]], i32 noundef 1)

  // ITANIUM:   %[[SIZE:.*]] = call i64 @llvm.objectsize.i64.p0(ptr %[[THIS:.*]], i1 false, i1 false, i1 false)
  // ITANIUM:   icmp uge i64 %[[SIZE]], 1
  // ITANIUM:   call void @_ZN1EC2Ei(ptr noundef nonnull align 1 dereferenceable(1) %[[THIS]], i32 noundef 1)

  // CHECK:     ret
}

// CHECK-LABEL: define {{.*}}member_call
void member_call(D &d) {
  // The pointer to the derived class is still checked.
  // CHECK:     %[[SIZE:.*]] = call i64 @llvm.objectsize.i64.p0(ptr %[[D:.*]], i1 false, i1 false, i1 false)
  // CHECK:     icmp uge i64 %[[SIZE]], 8

  // MSVC:      %[[E:.*]] = getelementptr inbounds i8, ptr %[[D]], i64 8
  // MSVC-NOT:  call i64 @llvm.objectsize
  // MSVC:      call void @"?f@E@@QEAAXXZ"(ptr noundef nonnull align 1 %[[E]])

  // ITANIUM:   %[[SIZE:.*]] = call i64 @llvm.objectsize.i64.p0(ptr %[[D]], i1 false, i1 false, i1 false)
  // ITANIUM:   icmp uge i64 %[[SIZE]], 1
  // ITANIUM:   call void @_ZN1E1fEv(ptr noundef nonnull align 1 dereferenceable(1) %[[D]])

  // CHECK:     ret void
  d.f();
}

// CHECK-LABEL: define {{.*}}reference_binding
void reference_binding(D &d) {
  // CHECK:     %[[SIZE:.*]] = call i64 @llvm.objectsize.i64.p0(ptr %[[D:.*]], i1 false, i1 false, i1 false)
  // CHECK:     icmp uge i64 %[[SIZE]], 8

  // MSVC:      %[[E:.*]] = getelementptr inbounds i8, ptr %[[D]], i64 8
  // MSVC-NOT:  call i64 @llvm.objectsize
  // MSVC:      call void @"?use@@YAXAEAUE@@@Z"(ptr noundef nonnull align 1 %[[E]])

  // ITANIUM:   %[[SIZE:.*]] = call i64 @llvm.objectsize.i64.p0(ptr %[[D]], i1 false, i1 false, i1 false)
  // ITANIUM:   icmp uge i64 %[[SIZE]], 1
  // ITANIUM:   call void @_Z3useR1E(ptr noundef nonnull align 1 dereferenceable(1) %[[D]])

  // CHECK:     ret void
  use(d);
}

// A final class can't be a base class, so an object of that type always has
// its full size available, under either ABI.
//
// CHECK-LABEL: define {{.*}}final_class
// CHECK-SAME:  (ptr noundef nonnull align 1 dereferenceable(1) %f)
void final_class(F &f) {
  // CHECK:     %[[SIZE:.*]] = call i64 @llvm.objectsize.i64.p0(ptr %[[F:.*]], i1 false, i1 false, i1 false)
  // CHECK:     icmp uge i64 %[[SIZE]], 1
  // CHECK:     call void @{{.*}}(ptr noundef nonnull align 1 dereferenceable(1) %[[F]])
  // CHECK:     ret void
  f.f();
}
