// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -finclude-default-header -emit-llvm \
// RUN:   -disable-llvm-passes -o - %s | llvm-cxxfilt | FileCheck %s --check-prefixes=CHECK,CHECK-LAYOUT1
// RUN: %clang_cc1 -triple dxil-pc-shadermodel6.6-library -finclude-default-header -emit-llvm \
// RUN:   -disable-llvm-passes -DEMPTY_FIELDS -o - %s | llvm-cxxfilt | FileCheck %s --check-prefixes=CHECK,CHECK-LAYOUT2

#ifdef EMPTY_FIELDS

struct EmptyStruct {
};

struct MyStruct {
  RWBuffer<float> Buf;
  EmptyStruct ES;
  float EA[0];
  EmptyStruct ESA[5];
};

#else

struct MyStruct {
  RWBuffer<float> Buf;
};

#endif

struct WrappaStruct {
  MyStruct s[2];
};

struct DerivStruct : MyStruct {
  RWStructuredBuffer<int> BufArr[2];
};

MyStruct gs;
WrappaStruct gw;
DerivStruct gd;

cbuffer CB {
  MyStruct cbs;
  WrappaStruct cbw;
  DerivStruct cbd;
}

// Resource record types
// CHECK-DAG: %"class.hlsl::RWBuffer" = type { target("dx.TypedBuffer", float, 1, 0, 0) }
// CHECK-DAG: %"class.hlsl::RWStructuredBuffer" = type { target("dx.RawBuffer", i32, 1, 0), target("dx.RawBuffer", i32, 1, 0) }

// Struct types (default address space)
// CHECK-LAYOUT1-DAG: %struct.MyStruct = type { %"class.hlsl::RWBuffer" }
// CHECK-LAYOUT1-DAG: %struct.WrappaStruct = type { [2 x %struct.MyStruct] }
// CHECK-LAYOUT1-DAG: %struct.DerivStruct = type { [[MYSTRUCT_BASE:%struct.MyStruct]], [2 x %"class.hlsl::RWStructuredBuffer"] }

// CHECK-LAYOUT2-DAG: %struct.MyStruct = type <{ %"class.hlsl::RWBuffer", i8, [0 x float], [5 x %struct.EmptyStruct], [2 x i8] }>
// CHECK-LAYOUT2-DAG: %struct.EmptyStruct = type { i8 }
// CHECK-LAYOUT2-DAG: %struct.WrappaStruct = type { [2 x %struct.MyStruct] }
// CHECK-LAYOUT2-DAG: %struct.DerivStruct = type <{ [[MYSTRUCT_BASE:%struct.MyStruct.base]], [2 x %"class.hlsl::RWStructuredBuffer"], [2 x i8] }>
// CHECK-LAYOUT2-DAG: %struct.MyStruct.base = type <{ %"class.hlsl::RWBuffer", i8, [0 x float], [5 x %struct.EmptyStruct] }>

// Resource globals associated with the intangible global structs instances
// CHECK: @gs.Buf = internal global %"class.hlsl::RWBuffer" poison, align 4
// CHECK: @gw.s.0.Buf = internal global %"class.hlsl::RWBuffer" poison, align 4
// CHECK: @gw.s.1.Buf = internal global %"class.hlsl::RWBuffer" poison, align 4
// CHECK: @"_ZL16gd.MyStruct::Buf" = internal global %"class.hlsl::RWBuffer" poison, align 4
// CHECK: @cbs.Buf = internal global %"class.hlsl::RWBuffer" poison, align 4
// CHECK: @cbw.s.0.Buf = internal global %"class.hlsl::RWBuffer" poison, align 4
// CHECK: @cbw.s.1.Buf = internal global %"class.hlsl::RWBuffer" poison, align 4
// CHECK: @"_ZL17cbd.MyStruct::Buf" = internal global %"class.hlsl::RWBuffer" poison, align 4

// Struct globals
// CHECK: @gs = external hidden global %struct.MyStruct, align 4
// CHECK: @cbs = external hidden global %struct.MyStruct, align 4
// CHECK: @gw = external hidden global %struct.WrappaStruct, align 1
// CHECK: @cbw = external hidden global %struct.WrappaStruct, align 1
// CHECK: @gd = external hidden global %struct.DerivStruct, align 4
// CHECK: @cbd = external hidden global %struct.DerivStruct, align 4

void useMyStruct(MyStruct s) {}

void useWrappaStruct(WrappaStruct w) {}

void useDerivStruct(DerivStruct d) {}

// Struct with one resource - local initialization
// CHECK-LABEL: case1
void case1() {
// CHECK: %s1 = alloca %struct.MyStruct, align 4
// CHECK: %s2 = alloca %struct.MyStruct, align 4

// CHECK: [[S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s1, i32 0, i32 0
// CHECK: store ptr @gs.Buf, ptr [[S1_BUF_PTR]], align 4
  MyStruct s1 = gs;

// CHECK: [[S2_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s2, i32 0, i32 0
// CHECK: store ptr @cbs.Buf, ptr [[S2_BUF_PTR]], align 4
  MyStruct s2 = cbs;

// CHECK: ret void
}

// Struct with one resource - assignment
// CHECK-LABEL: case2
void case2() {
// CHECK: %s = alloca %struct.MyStruct, align 4
// CHECK: [[TMP1:%.*]] = alloca %struct.MyStruct, align 4
// CHECK: [[TMP2:%.*]] = alloca %struct.MyStruct, align 4
  MyStruct s;

// CHECK: [[S_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s, i32 0, i32 0
// CHECK: store ptr @gs.Buf, ptr [[S_BUF_PTR]], align 4

// result of the assignment expression passed along in a temporary
// CHECK-LAYOUT1: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP1]], ptr align 4 %s, i32 [[MYSTRUCT_SIZE:4]], i1 false)
// CHECK-LAYOUT2: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP1]], ptr align 4 %s, i32 [[MYSTRUCT_SIZE:12]], i1 false)
  s = gs;

// CHECK: [[S_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s, i32 0, i32 0
// CHECK: store ptr @cbs.Buf, ptr [[S_BUF_PTR]], align 4

// result of the assignment expression passed along in a temporary
// CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP2]], ptr align 4 %s, i32 [[MYSTRUCT_SIZE]], i1 false)
  s = cbs;
}

// Struct with one resource - function argument
// CHECK-LABEL: case3
void case3() {
// CHECK: [[TMP1:%.*]] = alloca %struct.MyStruct, align 4
// CHECK: [[TMP2:%.*]] = alloca %struct.MyStruct, align 4

// CHECK: [[TMP1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP1]], i32 0, i32 0
// CHECK: store ptr @gs.Buf, ptr [[TMP1_BUF_PTR]], align 4
// CHECK: call void @useMyStruct(MyStruct)(ptr {{.*}} [[TMP1]])
  useMyStruct(gs); 

// CHECK: [[TMP2_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP2]], i32 0, i32 0
// CHECK: store ptr @cbs.Buf, ptr [[TMP2_BUF_PTR]], align 4
// CHECK: call void @useMyStruct(MyStruct)(ptr {{.*}} [[TMP2]])
  useMyStruct(cbs); 
}

// Struct with struct array with resources - local initialization
// CHECK-LABEL: case4
void case4() {
// CHECK: %w1 = alloca %struct.WrappaStruct, align 1
// CHECK: %w2 = alloca %struct.WrappaStruct, align 1

// w1.s
// CHECK: [[W1_S_PTR:%.*]] = getelementptr inbounds %struct.WrappaStruct, ptr %w1, i32 0, i32 0

// w1.s[0].Buf
// CHECK: [[W1_S0_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W1_S_PTR]], i32 0, i32 0
// CHECK: [[W1_S0_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W1_S0_PTR]], i32 0, i32 0
// CHECK: store ptr @gw.s.0.Buf, ptr [[W1_S0_BUF_PTR]], align 4

// w1.s[1].Buf
// CHECK: [[W1_S1_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W1_S_PTR]], i32 0, i32 1
// CHECK: [[W1_S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W1_S1_PTR]], i32 0, i32 0
// CHECK: store ptr @gw.s.1.Buf, ptr [[W1_S1_BUF_PTR]], align 4
  WrappaStruct w1 = gw;

// w2.s
// CHECK: [[W2_S_PTR:%.*]] = getelementptr inbounds %struct.WrappaStruct, ptr %w2, i32 0, i32 0

// w2.s[0].Buf
// CHECK: [[W2_S0_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W2_S_PTR]], i32 0, i32 0
// CHECK: [[W2_S0_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W2_S0_PTR]], i32 0, i32 0
// CHECK: store ptr @cbw.s.0.Buf, ptr [[W2_S0_BUF_PTR]], align 4

// w2.s[1].Buf
// CHECK: [[W2_S1_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W2_S_PTR]], i32 0, i32 1
// CHECK: [[W2_S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W2_S1_PTR]], i32 0, i32 0
// CHECK: store ptr @cbw.s.1.Buf, ptr [[W2_S1_BUF_PTR]], align 4
  WrappaStruct w2 = cbw;

// CHECK: ret void
}

// Struct with struct array with resources - assignment
// CHECK-LABEL: case5
void case5() {
// CHECK: %w = alloca %struct.WrappaStruct, align 1
// CHECK: [[TMP1:%.*]] = alloca %struct.WrappaStruct, align 1
// CHECK: [[TMP2:%.*]] = alloca %struct.WrappaStruct, align 1
  WrappaStruct w;

// w.s
// CHECK: [[W_S_PTR:%.*]] = getelementptr inbounds %struct.WrappaStruct, ptr %w, i32 0, i32 0

// w.s[0].Buf
// CHECK: [[W_S0_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W_S_PTR]], i32 0, i32 0
// CHECK: [[W_S0_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W_S0_PTR]], i32 0, i32 0
// CHECK: store ptr @gw.s.0.Buf, ptr [[W_S0_BUF_PTR]], align 4

// w.s[1].Buf
// CHECK: [[W_S1_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W_S_PTR]], i32 0, i32 1
// CHECK: [[W_S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W_S1_PTR]], i32 0, i32 0
// CHECK: store ptr @gw.s.1.Buf, ptr [[W_S1_BUF_PTR]], align 4

// result of the assignment expression passed along in a temporary
// CHECK-LAYOUT1: call void @llvm.memcpy.p0.p0.i32(ptr align 1 [[TMP1]], ptr align 1 %w, i32 [[WRAPPASTRUCT_SIZE:8]], i1 false)
// CHECK-LAYOUT2: call void @llvm.memcpy.p0.p0.i32(ptr align 1 [[TMP1]], ptr align 1 %w, i32 [[WRAPPASTRUCT_SIZE:24]], i1 false)
  w = gw;

// w.s
// CHECK: [[W_S_PTR:%.*]] = getelementptr inbounds %struct.WrappaStruct, ptr %w, i32 0, i32 0

// w.s[0].Buf
// CHECK: [[W_S0_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W_S_PTR]], i32 0, i32 0
// CHECK: [[W_S0_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W_S0_PTR]], i32 0, i32 0
// CHECK: store ptr @cbw.s.0.Buf, ptr [[W_S0_BUF_PTR]], align 4

// w.s[1].Buf
// CHECK: [[W_S1_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[W_S_PTR]], i32 0, i32 1
// CHECK: [[W_S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[W_S1_PTR]], i32 0, i32 0
// CHECK: store ptr @cbw.s.1.Buf, ptr [[W_S1_BUF_PTR]], align 4

// result of the assignment expression passed along in a temporary
// CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 1 [[TMP2]], ptr align 1 %w, i32 [[WRAPPASTRUCT_SIZE]], i1 false)
  w = cbw;
}

// Struct with struct array with resources - function argument
// CHECK-LABEL: case6
void case6() {
// CHECK: [[TMP1:%.*]] = alloca %struct.WrappaStruct, align 1
// CHECK: [[TMP2:%.*]] = alloca %struct.WrappaStruct, align 1

// tmp1.s
// CHECK: [[TMP1_S_PTR:%.*]] = getelementptr inbounds %struct.WrappaStruct, ptr [[TMP1]], i32 0, i32 0

// tmp1.s[0].Buf
// CHECK: [[TMP1_S0_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[TMP1_S_PTR]], i32 0, i32 0
// CHECK: [[TMP1_S0_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP1_S0_PTR]], i32 0, i32 0
// CHECK: store ptr @gw.s.0.Buf, ptr [[TMP1_S0_BUF_PTR]], align 4

// tmp1.s[1].Buf
// CHECK: [[TMP1_S1_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[TMP1_S_PTR]], i32 0, i32 1
// CHECK: [[TMP1_S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP1_S1_PTR]], i32 0, i32 0
// CHECK: store ptr @gw.s.1.Buf, ptr [[TMP1_S1_BUF_PTR]], align 4

// CHECK: call void @useWrappaStruct(WrappaStruct)(ptr {{.*}} [[TMP1]])
  useWrappaStruct(gw);

// tmp2.s
// CHECK: [[TMP2_S_PTR:%.*]] = getelementptr inbounds %struct.WrappaStruct, ptr [[TMP2]], i32 0, i32 0

// tmp2.s[0].Buf
// CHECK: [[TMP2_S0_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[TMP2_S_PTR]], i32 0, i32 0
// CHECK: [[TMP2_S0_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP2_S0_PTR]], i32 0, i32 0
// CHECK: store ptr @cbw.s.0.Buf, ptr [[TMP2_S0_BUF_PTR]], align 4

// tmp2.s[1].Buf
// CHECK: [[TMP2_S1_PTR:%.*]] = getelementptr inbounds [2 x %struct.MyStruct], ptr [[TMP2_S_PTR]], i32 0, i32 1
// CHECK: [[TMP2_S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP2_S1_PTR]], i32 0, i32 0
// CHECK: store ptr @cbw.s.1.Buf, ptr [[TMP2_S1_BUF_PTR]], align 4

// CHECK: call void @useWrappaStruct(WrappaStruct)(ptr {{.*}} [[TMP2]])
  useWrappaStruct(cbw);
}

// Struct with inheritance and resource array with counters - local initialization
// CHECK-LABEL: case7
void case7() {
// CHECK: %d1 = alloca %struct.DerivStruct, align 4
// CHECK: %d2 = alloca %struct.DerivStruct, align 4

// d1.MyStruct::Buf
// CHECK: [[D1_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d1, i32 0, i32 0
// CHECK: [[D1_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[D1_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL16gd.MyStruct::Buf", ptr [[D1_BUF_PTR]], align 4

// d1.BufArr
// CHECK: [[D1_BUFARR_ARRAY_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d1, i32 0, i32 1

// d1.BufArr[0]
// CHECK: [[D1_BUFARR_0_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D1_BUFARR_ARRAY_PTR]], i32 0, i32 0

// CHECK: call void [[CREATE_WITH_COUNTER:@hlsl::RWStructuredBuffer<int>::__createFromImplicitBindingWithImplicitCounter\([^)]*\)]]
// CHECK-SAME: (ptr {{.*}} sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D1_BUFARR_0_PTR]],
// CHECK-SAME: i32 noundef 4, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @gd.BufArr.str, i32 noundef 5)
  
// d1.BufArr[1]
// CHECK: [[D1_BUFARR_1_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D1_BUFARR_ARRAY_PTR]], i32 0, i32 1
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D1_BUFARR_1_PTR]],
// CHECK-SAME: i32 noundef 4, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @gd.BufArr.str, i32 noundef 5)
  DerivStruct d1 = gd;

// d2.MyStruct::Buf
// CHECK: [[D2_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d2, i32 0, i32 0
// CHECK: [[D2_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[D2_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL17cbd.MyStruct::Buf", ptr [[D2_BUF_PTR]], align 4

// d2.BufArr
// CHECK: [[D2_BUFARR_ARRAY_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d2, i32 0, i32 1

// d2.BufArr[0]
// CHECK: [[D2_BUFARR_0_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D2_BUFARR_ARRAY_PTR]], i32 0, i32 0
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D2_BUFARR_0_PTR]],
// CHECK-SAME: i32 noundef 10, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @cbd.BufArr.str, i32 noundef 11)

// d2.BufArr[1]
// CHECK: [[D2_BUFARR_1_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D2_BUFARR_ARRAY_PTR]], i32 0, i32 1
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D2_BUFARR_1_PTR]],
// CHECK-SAME: i32 noundef 10, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @cbd.BufArr.str, i32 noundef 11)
  DerivStruct d2 = cbd;

// CHECK: ret void
}

// Struct with inheritance and resource array with counters - assignment
// CHECK-LABEL: case8
void case8() {
// CHECK: %d2 = alloca %struct.DerivStruct, align 4
// CHECK: [[TMP1:%.*]] = alloca %struct.DerivStruct, align 4
// CHECK: [[TMP2:%.*]] = alloca %struct.DerivStruct, align 4
  DerivStruct d2;

// d2.MyStruct::Buf
// CHECK: [[D2_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d2, i32 0, i32 0
// CHECK: [[D2_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[D2_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL16gd.MyStruct::Buf", ptr [[D2_BUF_PTR]], align 4

// d2.BufArr
// CHECK: [[D2_BUFARR_ARRAY_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d2, i32 0, i32 1

// d2.BufArr[0]
// CHECK: [[D2_BUFARR_0_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D2_BUFARR_ARRAY_PTR]], i32 0, i32 0
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D2_BUFARR_0_PTR]],
// CHECK-SAME:i32 noundef 4, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @gd.BufArr.str, i32 noundef 5)

// d2.BufArr[1]
// CHECK: [[D2_BUFARR_1_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D2_BUFARR_ARRAY_PTR]], i32 0, i32 1
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D2_BUFARR_1_PTR]],
// CHECK-SAME:i32 noundef 4, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @gd.BufArr.str, i32 noundef 5)

// result of the assignment expression passed along in a temporary
// CHECK-LAYOUT1: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP1]], ptr align 4 %d2, i32 [[WRAPPASTRUCT_SIZE:20]], i1 false)
// CHECK-LAYOUT2: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP1]], ptr align 4 %d2, i32 [[WRAPPASTRUCT_SIZE:28]], i1 false)
  d2 = gd;

// d2.MyStruct::Buf
// CHECK: [[D2_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d2, i32 0, i32 0
// CHECK: [[D2_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[D2_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL17cbd.MyStruct::Buf", ptr [[D2_BUF_PTR]], align 4

// d2.BufArr
// CHECK: [[D2_BUFARR_ARRAY_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %d2, i32 0, i32 1

// d2.BufArr[0]
// CHECK: [[D2_BUFARR_0_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D2_BUFARR_ARRAY_PTR]], i32 0, i32 0
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D2_BUFARR_0_PTR]],
// CHECK-SAME: i32 noundef 10, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @cbd.BufArr.str, i32 noundef 11)

// d2.BufArr[1]
// CHECK: [[D2_BUFARR_1_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[D2_BUFARR_ARRAY_PTR]], i32 0, i32 1
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[D2_BUFARR_1_PTR]],
// CHECK-SAME: i32 noundef 10, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @cbd.BufArr.str, i32 noundef 11)

// result of the assignment expression passed along in a temporary
// CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP2]], ptr align 4 %d2, i32 [[WRAPPASTRUCT_SIZE]], i1 false)
  d2 = cbd;
}

// Struct with inheritance and resource array with counters - function argument
// CHECK-LABEL: case9
void case9() {
// CHECK: [[TMP1:%.*]] = alloca %struct.DerivStruct, align 4
// CHECK: [[TMP2:%.*]] = alloca %struct.DerivStruct, align 4

// tmp1.MyStruct::Buf
// CHECK: [[TMP1_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP1]], i32 0, i32 0
// CHECK: [[TMP1_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[TMP1_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL16gd.MyStruct::Buf", ptr [[TMP1_BUF_PTR]], align 4

// tmp1.BufArr
// CHECK: [[TMP1_BUFARR_ARRAY_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP1]], i32 0, i32 1

// tmp1.BufArr[0]
// CHECK: [[TMP1_BUFARR_0_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[TMP1_BUFARR_ARRAY_PTR]], i32 0, i32 0
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[TMP1_BUFARR_0_PTR]],
// CHECK-SAME: i32 noundef 4, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @gd.BufArr.str, i32 noundef 5)

// tmp1.BufArr[1]
// CHECK: [[TMP1_BUFARR_1_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[TMP1_BUFARR_ARRAY_PTR]], i32 0, i32 1
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[TMP1_BUFARR_1_PTR]],
// CHECK-SAME: i32 noundef 4, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @gd.BufArr.str, i32 noundef 5)

// CHECK: call void @useDerivStruct(DerivStruct)(ptr {{.*}} [[TMP1]])
  useDerivStruct(gd);

// tmp2.MyStruct::Buf
// CHECK: [[TMP2_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP2]], i32 0, i32 0
// CHECK: [[TMP2_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[TMP2_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL17cbd.MyStruct::Buf", ptr [[TMP2_BUF_PTR]], align 4

// tmp2.BufArr
// CHECK: [[TMP2_BUFARR_ARRAY_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP2]], i32 0, i32 1

// tmp2.BufArr[0]
// CHECK: [[TMP2_BUFARR_0_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[TMP2_BUFARR_ARRAY_PTR]], i32 0, i32 0
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[TMP2_BUFARR_0_PTR]],
// CHECK-SAME: i32 noundef 10, i32 noundef 0, i32 noundef 2, i32 noundef 0, ptr noundef @cbd.BufArr.str, i32 noundef 11)

// tmp2.BufArr[1]
// CHECK: [[TMP2_BUFARR_1_PTR:%.*]] = getelementptr [2 x %"class.hlsl::RWStructuredBuffer"], ptr [[TMP2_BUFARR_ARRAY_PTR]], i32 0, i32 1
// CHECK: call void [[CREATE_WITH_COUNTER]]{{.*}}(ptr {{.*}}sret(%"class.hlsl::RWStructuredBuffer") align 4 [[TMP2_BUFARR_1_PTR]],
// CHECK-SAME: i32 noundef 10, i32 noundef 0, i32 noundef 2, i32 noundef 1, ptr noundef @cbd.BufArr.str, i32 noundef 11)

// CHECK: call void @useDerivStruct(DerivStruct)(ptr {{.*}} [[TMP2]])
  useDerivStruct(cbd);

// CHECK: ret void
}

// Member access to MyStruct and use in initialization
// CHECK-LABEL: case10
void case10() {
// CHECK: [[TMP1:%.*]] = alloca %struct.DerivStruct, align 4
// CHECK: [[TMP2:%.*]] = alloca %struct.DerivStruct, align 4

// s1.Buf
// CHECK: [[S1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s1, i32 0, i32 0
// CHECK: store ptr @gw.s.0.Buf, ptr [[S1_BUF_PTR]], align 4
  MyStruct s1 = gw.s[0];

// s2.Buf
// CHECK: [[S2_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s2, i32 0, i32 0
// CHECK: store ptr @cbw.s.1.Buf, ptr [[S2_BUF_PTR]], align 4
  MyStruct s2 = cbw.s[1];

// CHECK: [[TMP1_MYSTRUCT_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr %tmp, i32 0, i32 0
// CHECK: [[TMP1_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[TMP1_MYSTRUCT_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL16gd.MyStruct::Buf", ptr [[TMP1_BUF_PTR]], align 4
// CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 4 %s3, ptr align 4 [[TMP1]], i32 [[MYSTRUCT_SIZE]], i1 false)
  MyStruct s3 = gd;

// CHECK: [[TMP2_MYSTRUCT_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP2]], i32 0, i32 0
// CHECK: [[TMP2_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[TMP2_MYSTRUCT_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL17cbd.MyStruct::Buf", ptr [[TMP2_BUF_PTR]], align 4
// CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 4 %s4, ptr align 4 [[TMP2]], i32 [[MYSTRUCT_SIZE]], i1 false)
  MyStruct s4 = cbd;
}

// Member access to MyStruct and use in assignment for MyStruct
// CHECK-LABEL: case11
void case11() {
// CHECK: [[TMP1:%.*]] = alloca %struct.DerivStruct, align 4
// CHECK: [[TMP2:%.*]] = alloca %struct.DerivStruct, align 4
  MyStruct s;
  
// CHECK: [[S_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s, i32 0, i32 0
// CHECK: store ptr @gw.s.0.Buf, ptr [[S_BUF_PTR]], align 4
  s = gw.s[0];

// CHECK: [[S_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr %s, i32 0, i32 0
// CHECK: store ptr @cbw.s.1.Buf, ptr [[S_BUF_PTR]], align 4
  s = cbw.s[1];

// CHECK: [[GD_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP1]], i32 0, i32 0
// CHECK: [[GD_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[GD_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL16gd.MyStruct::Buf", ptr [[GD_BUF_PTR]], align 4
// CHECK-LAYOUT1: call void @llvm.memcpy.p0.p0.i32(ptr align 4 %s, ptr align 4 [[TMP1]], i32 [[MYSTRUCT_BASE_SIZE:4]], i1 false)
// CHECK-LAYOUT2: call void @llvm.memcpy.p0.p0.i32(ptr align 4 %s, ptr align 4 [[TMP1]], i32 [[MYSTRUCT_BASE_SIZE:10]], i1 false)
  s = gd;

// cbd temporary: MyStruct::Buf
// CHECK: [[CBD_BASE_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP2]], i32 0, i32 0
// CHECK: [[CBD_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[CBD_BASE_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL17cbd.MyStruct::Buf", ptr [[CBD_BUF_PTR]], align 4
// CHECK-LAYOUT1: call void @llvm.memcpy.p0.p0.i32(ptr align 4 %s, ptr align 4 [[TMP2]], i32 [[MYSTRUCT_BASE_SIZE]], i1 false)

  s = cbd;
}

// Member access to MyStruct and use as function argument
// CHECK-LABEL: case12
void case12() {
// CHECK: [[TMP1:%.*]] = alloca %struct.MyStruct, align 4
// CHECK: [[TMP2:%.*]] = alloca %struct.MyStruct, align 4
// CHECK: [[TMP3:%.*]] = alloca %struct.MyStruct, align 4
// CHECK: [[TMP4:%.*]] = alloca %struct.DerivStruct, align 4
// CHECK: [[TMP5:%.*]] = alloca %struct.MyStruct, align 4
// CHECK: [[TMP6:%.*]] = alloca %struct.DerivStruct, align 4

// CHECK: [[TMP1_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP1]], i32 0, i32 0
// CHECK: store ptr @gw.s.0.Buf, ptr [[TMP1_BUF_PTR]], align 4
// CHECK: call void @useMyStruct(MyStruct)(ptr {{.*}} [[TMP1]])
  useMyStruct(gw.s[0]);

// CHECK: [[TMP2_BUF_PTR:%.*]] = getelementptr inbounds %struct.MyStruct, ptr [[TMP2]], i32 0, i32 0
// CHECK: store ptr @cbw.s.1.Buf, ptr [[TMP2_BUF_PTR]], align 4
// CHECK: call void @useMyStruct(MyStruct)(ptr {{.*}} [[TMP2]])
  useMyStruct(cbw.s[1]);

// CHECK: [[TMP4_MYSTRUCT_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP4]], i32 0, i32 0
// CHECK: [[TMP4_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[TMP4_MYSTRUCT_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL16gd.MyStruct::Buf", ptr [[TMP4_BUF_PTR]], align 4
// CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP3]], ptr align 4 [[TMP4]], i32 [[MYSTRUCT_SIZE]], i1 false)
// CHECK: call void @useMyStruct(MyStruct)(ptr {{.*}} [[TMP3]])
  useMyStruct(gd);

// cbd temporary: MyStruct::Buf
// CHECK: [[TMP6_MYSTRUCT_PTR:%.*]] = getelementptr inbounds %struct.DerivStruct, ptr [[TMP6]], i32 0, i32 0
// CHECK: [[TMP6_BUF_PTR:%.*]] = getelementptr inbounds [[MYSTRUCT_BASE]], ptr [[TMP6_MYSTRUCT_PTR]], i32 0, i32 0
// CHECK: store ptr @"_ZL17cbd.MyStruct::Buf", ptr [[TMP6_BUF_PTR]], align 4
// CHECK: call void @llvm.memcpy.p0.p0.i32(ptr align 4 [[TMP5]], ptr align 4 [[TMP6]], i32 [[MYSTRUCT_SIZE]], i1 false)
// CHECK: call void @useMyStruct(MyStruct)(ptr {{.*}} [[TMP5]])
  useMyStruct(cbd);
}
