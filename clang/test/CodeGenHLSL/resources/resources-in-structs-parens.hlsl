// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -DWITH_VALUE=1 -emit-llvm -disable-llvm-passes -o - %s | llvm-cxxfilt | FileCheck %s --check-prefixes=CHECK,CHECK-WITH-VALUE
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -DWITH_VALUE=0 -emit-llvm -disable-llvm-passes -o - %s | llvm-cxxfilt | FileCheck %s

struct A {
  RWBuffer<float> Buf;
#if WITH_VALUE
  float f;
#endif
};

A a[2] : register(u0);

struct B {
  A Members[2];
};

B b : register(u2);

// CHECK-LABEL: define hidden void @copy_array_base()()
// CHECK: store ptr @a.1.Buf, ptr
// CHECK-WITH-VALUE: load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @a, i32 16)
// CHECK: ret void
void copy_array_base() {
  A local = ((a))[(1)];
}

// CHECK-LABEL: define hidden void @copy_element()()
// CHECK: store ptr @a.0.Buf, ptr
// CHECK-WITH-VALUE: load float, ptr addrspace(2) @a
// CHECK: ret void
void copy_element() {
  A local = ((a[0]));
}

// CHECK-LABEL: define hidden void @access_nested_member()()
// CHECK: call {{.*}} ptr @hlsl::RWBuffer<float>::operator[](unsigned int) const(ptr {{.*}} @b.Members.1.Buf, i32 noundef 0)
// CHECK: store float 2.000000e+00, ptr
// CHECK: ret void
void access_nested_member() {
  (((b).Members)[1]).Buf[0] = 2.0f;
}

// CHECK-LABEL: define hidden void @copy_nested_member()()
// CHECK: store ptr @b.Members.1.Buf, ptr
// CHECK-WITH-VALUE: load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @b, i32 16)
// CHECK: ret void
void copy_nested_member() {
  A local = ((((b).Members)[1]));
}
