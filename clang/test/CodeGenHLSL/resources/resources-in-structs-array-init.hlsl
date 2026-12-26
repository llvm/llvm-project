// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -finclude-default-header \
// RUN:   -DWITH_VALUE -emit-llvm -disable-llvm-passes -o - %s | llvm-cxxfilt | FileCheck %s --check-prefixes=CHECK,CHECK-WITH-VALUE
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -finclude-default-header \
// RUN:   -emit-llvm -disable-llvm-passes -o - %s | llvm-cxxfilt | FileCheck %s

struct S {
  RWBuffer<float> Buf;
#ifdef WITH_VALUE
  float Value;
#endif
};

S Globals[2];

struct Wrapper {
  S Elements[2][2];
};

Wrapper GlobalWrapper;

struct ResourceArray {
  RWBuffer<float> Bufs[2];
  float Value;
};

ResourceArray GlobalResourceArrays[2];

// Global resource instances associated with the global structs

// CHECK-DAG: @Globals.0.Buf = internal global %"class.hlsl::RWBuffer" poison
// CHECK-DAG: @Globals.1.Buf = internal global %"class.hlsl::RWBuffer" poison
// CHECK-DAG: @GlobalWrapper.Elements.0.0.Buf = internal global %"class.hlsl::RWBuffer" poison
// CHECK-DAG: @GlobalWrapper.Elements.0.1.Buf = internal global %"class.hlsl::RWBuffer" poison
// CHECK-DAG: @GlobalWrapper.Elements.1.0.Buf = internal global %"class.hlsl::RWBuffer" poison
// CHECK-DAG: @GlobalWrapper.Elements.1.1.Buf = internal global %"class.hlsl::RWBuffer" poison

// Resource arrays do not have individual global resource instances, they are
// initialized on access.
// CHECK-DAG: @GlobalResourceArrays = external hidden addrspace(2) global [2 x %struct.ResourceArray]
// CHECK-DAG: @GlobalResourceArrays.0.Bufs.str = private unnamed_addr constant [28 x i8] c"GlobalResourceArrays.0.Bufs\00"
// CHECK-DAG: @GlobalResourceArrays.1.Bufs.str = private unnamed_addr constant [28 x i8] c"GlobalResourceArrays.1.Bufs\00"

// CHECK-LABEL: case1

// CHECK: [[LOCAL_0_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 0
// CHECK: [[LOCAL_0_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 0
// CHECK: store ptr @Globals.0.Buf, ptr [[LOCAL_0_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_0_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_0_VALUE:%.*]] = load float, ptr addrspace(2) @Globals, align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_0_VALUE]], ptr [[LOCAL_0_VALUE_PTR]], align 4

// CHECK: [[LOCAL_1_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 {{(4|8)}}
// CHECK: [[LOCAL_1_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 0
// CHECK: store ptr @Globals.1.Buf, ptr [[LOCAL_1_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_1_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_1_VALUE:%.*]] = load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @Globals, i32 16), align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_1_VALUE]], ptr [[LOCAL_1_VALUE_PTR]], align 4

// CHECK-NOT: arrayinit.body
// CHECK: ret void
void case1() {
  S Local[2] = Globals;
}

// CHECK-LABEL: case2
// CHECK: %Local = alloca [2 x [2 x %struct.S]]

// CHECK: [[LOCAL_0_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 0
// CHECK: [[LOCAL_0_0_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 0
// CHECK: [[LOCAL_0_0_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_0_PTR]], i32 0
// CHECK: store ptr @GlobalWrapper.Elements.0.0.Buf, ptr [[LOCAL_0_0_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_0_0_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_0_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_0_0_VALUE:%.*]] = load float, ptr addrspace(2) @GlobalWrapper, align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_0_0_VALUE]], ptr [[LOCAL_0_0_VALUE_PTR]], align 4

// CHECK: [[LOCAL_0_1_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 {{(4|8)}}
// CHECK: [[LOCAL_0_1_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_1_PTR]], i32 0
// CHECK: store ptr @GlobalWrapper.Elements.0.1.Buf, ptr [[LOCAL_0_1_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_0_1_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_1_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_0_1_VALUE:%.*]] = load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @GlobalWrapper, i32 16), align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_0_1_VALUE]], ptr [[LOCAL_0_1_VALUE_PTR]], align 4

// CHECK: [[LOCAL_1_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 {{(8|16)}}
// CHECK: [[LOCAL_1_0_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 0
// CHECK: [[LOCAL_1_0_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_0_PTR]], i32 0
// CHECK: store ptr @GlobalWrapper.Elements.1.0.Buf, ptr [[LOCAL_1_0_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_1_0_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_0_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_1_0_VALUE:%.*]] = load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @GlobalWrapper, i32 32), align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_1_0_VALUE]], ptr [[LOCAL_1_0_VALUE_PTR]], align 4

// CHECK: [[LOCAL_1_1_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 {{(4|8)}}
// CHECK: [[LOCAL_1_1_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_1_PTR]], i32 0
// CHECK: store ptr @GlobalWrapper.Elements.1.1.Buf, ptr [[LOCAL_1_1_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_1_1_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_1_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_1_1_VALUE:%.*]] = load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @GlobalWrapper, i32 48), align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_1_1_VALUE]], ptr [[LOCAL_1_1_VALUE_PTR]], align 4

// CHECK-NOT: arrayinit.body
// CHECK: ret void
void case2() {
  S Local[2][2] = GlobalWrapper.Elements;
}

// CHECK-LABEL: case3
// CHECK: %Local = alloca [2 x %struct.S]

// CHECK: [[LOCAL_0_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 0
// CHECK: [[LOCAL_0_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 0
// CHECK: store ptr @GlobalWrapper.Elements.1.0.Buf, ptr [[LOCAL_0_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_0_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_0_VALUE:%.*]] = load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @GlobalWrapper, i32 32), align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_0_VALUE]], ptr [[LOCAL_0_VALUE_PTR]], align 4

// CHECK: [[LOCAL_1_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 {{(4|8)}}
// CHECK: [[LOCAL_1_BUF_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 0
// CHECK: store ptr @GlobalWrapper.Elements.1.1.Buf, ptr [[LOCAL_1_BUF_PTR]], align 4
// CHECK-WITH-VALUE: [[LOCAL_1_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 4
// CHECK-WITH-VALUE: [[GLOBAL_1_VALUE:%.*]] = load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @GlobalWrapper, i32 48), align 4
// CHECK-WITH-VALUE: store float [[GLOBAL_1_VALUE]], ptr [[LOCAL_1_VALUE_PTR]], align 4

// CHECK-NOT: arrayinit.body
// CHECK: ret void
void case3() {
  S Local[2] = GlobalWrapper.Elements[1];
}

// CHECK-LABEL: case4
// CHECK: %Local = alloca [2 x %struct.ResourceArray]

// CHECK: [[LOCAL_0_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 0
// CHECK: [[LOCAL_0_BUFS_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 0
// CHECK: [[LOCAL_0_BUF_0_PTR:%.*]] = getelementptr i8, ptr [[LOCAL_0_BUFS_PTR]], i32 0
// CHECK: call void @{{.*}}__createFromImplicitBinding{{.*}}(ptr {{.*}} [[LOCAL_0_BUF_0_PTR]], i32 noundef 6, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @GlobalResourceArrays.0.Bufs.str)
// CHECK: [[LOCAL_0_BUF_1_PTR:%.*]] = getelementptr i8, ptr [[LOCAL_0_BUFS_PTR]], i32 4
// CHECK: call void @{{.*}}__createFromImplicitBinding{{.*}}(ptr {{.*}} [[LOCAL_0_BUF_1_PTR]], i32 noundef 6, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @GlobalResourceArrays.0.Bufs.str)
// CHECK: [[LOCAL_0_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_0_PTR]], i32 8
// CHECK: [[GLOBAL_0_VALUE:%.*]] = load float, ptr addrspace(2) @GlobalResourceArrays, align 4
// CHECK: store float [[GLOBAL_0_VALUE]], ptr [[LOCAL_0_VALUE_PTR]], align 4

// CHECK: [[LOCAL_1_PTR:%.*]] = getelementptr inbounds i8, ptr %Local, i32 12
// CHECK: [[LOCAL_1_BUFS_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 0
// CHECK: [[LOCAL_1_BUF_0_PTR:%.*]] = getelementptr i8, ptr [[LOCAL_1_BUFS_PTR]], i32 0
// CHECK: call void @{{.*}}__createFromImplicitBinding{{.*}}(ptr {{.*}} [[LOCAL_1_BUF_0_PTR]], i32 noundef 7, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @GlobalResourceArrays.1.Bufs.str)
// CHECK: [[LOCAL_1_BUF_1_PTR:%.*]] = getelementptr i8, ptr [[LOCAL_1_BUFS_PTR]], i32 4
// CHECK: call void @{{.*}}__createFromImplicitBinding{{.*}}(ptr {{.*}} [[LOCAL_1_BUF_1_PTR]], i32 noundef 7, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @GlobalResourceArrays.1.Bufs.str)
// CHECK: [[LOCAL_1_VALUE_PTR:%.*]] = getelementptr inbounds i8, ptr [[LOCAL_1_PTR]], i32 8
// CHECK: [[GLOBAL_1_VALUE:%.*]] = load float, ptr addrspace(2) getelementptr inbounds nuw (i8, ptr addrspace(2) @GlobalResourceArrays, i32 16), align 4
// CHECK: store float [[GLOBAL_1_VALUE]], ptr [[LOCAL_1_VALUE_PTR]], align 4

// CHECK-NOT: arrayinit.body
// CHECK: ret void
void case4() {
  ResourceArray Local[2] = GlobalResourceArrays;
}
