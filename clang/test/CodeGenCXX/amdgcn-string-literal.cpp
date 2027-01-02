// RUN: %clang_cc1 -triple amdgpu-amd-amdhsa -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple spirv64-amd-amdhsa -emit-llvm %s -o - | FileCheck %s --check-prefix=SPIRV

// CHECK: @.str = private unnamed_addr addrspace(4) constant [6 x i8] c"g_str\00", align 1
// CHECK: @g_str ={{.*}} addrspace(1) global ptr addrspacecast (ptr addrspace(4) @.str to ptr), align 8
// CHECK: @g_array ={{.*}} addrspace(1) global [8 x i8] c"g_array\00", align 1
// CHECK: @.str.1 = private unnamed_addr addrspace(4) constant [6 x i8] c"l_str\00", align 1
// CHECK: @__const._Z1fv.l_array = private unnamed_addr addrspace(4) constant [8 x i8] c"l_array\00", align 1
// CHECK: @__const._Z1fv.l_int_array = private unnamed_addr addrspace(4) constant [3 x i32] [i32 1, i32 2, i32 3], align 4

// SPIRV: @.str = private unnamed_addr addrspace(1) constant [6 x i8] c"g_str\00", align 1
// SPIRV: @g_str ={{.*}} addrspace(1) global ptr addrspace(4) addrspacecast (ptr addrspace(1) @.str to ptr addrspace(4)), align 8
// SPIRV: @g_array ={{.*}} addrspace(1) global [8 x i8] c"g_array\00", align 1
// SPIRV: @.str.1 = private unnamed_addr addrspace(1) constant [6 x i8] c"l_str\00", align 1
// SPIRV: @__const._Z1fv.l_array = private unnamed_addr addrspace(1) constant [8 x i8] c"l_array\00", align 1
// SPIRV: @__const._Z1fv.l_int_array = private unnamed_addr addrspace(1) constant [3 x i32] [i32 1, i32 2, i32 3], align 4

const char* g_str = "g_str";
char g_array[] = "g_array";

void g(const char* p);

// CHECK-LABEL: define{{.*}} void @_Z1fv()
// SPIRV-LABEL: define{{.*}} void @_Z1fv()
void f() {
  const char* l_str = "l_str";

  // CHECK: call void @llvm.memcpy.p0.p4.i64
  // SPIRV: call{{.*}} void @llvm.memcpy.p4.p1.i64
  char l_array[] = "l_array";

  // CHECK: call void @llvm.memcpy.p0.p4.i64({{.*}} @__const._Z1fv.l_int_array
  // SPIRV: call{{.*}} void @llvm.memcpy.p4.p1.i64({{.*}} @__const._Z1fv.l_int_array
  int l_int_array[] = {1, 2, 3};

  g(g_str);
  g(g_array);
  g(l_str);
  g(l_array);

  const char* p = g_str;
  g(p);
}

// CHECK-LABEL: define{{.*}} void @_Z1ev
void e() {
  g("string literal");
  g("string literal");
}
