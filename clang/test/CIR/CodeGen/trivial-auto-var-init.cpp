// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -fclangir -ftrivial-auto-var-init=zero -emit-cir %s -o %t.zero.cir
// RUN: FileCheck --input-file=%t.zero.cir %s --check-prefixes=CIR-COMMON,CIR-ZERO
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -fclangir -ftrivial-auto-var-init=zero -emit-llvm %s -o %t.zero.ll
// RUN: FileCheck --input-file=%t.zero.ll %s --check-prefixes=LLVM-COMMON,LLVM-ZERO --implicit-check-not=" undef"
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -ftrivial-auto-var-init=zero -emit-llvm %s -o %t.zero.og.ll
// RUN: FileCheck --input-file=%t.zero.og.ll %s --check-prefixes=LLVM-COMMON,LLVM-ZERO --implicit-check-not=" undef"
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -fclangir -ftrivial-auto-var-init=pattern -emit-cir %s -o %t.pattern.cir
// RUN: FileCheck --input-file=%t.pattern.cir %s --check-prefixes=CIR-COMMON,CIR-PATTERN
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -fclangir -ftrivial-auto-var-init=pattern -emit-llvm %s -o %t.pattern.ll
// RUN: FileCheck --input-file=%t.pattern.ll %s --check-prefixes=LLVM-COMMON,LLVM-PATTERN,CIR-LLVM-PATTERN --implicit-check-not=" undef"
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -ftrivial-auto-var-init=pattern -emit-llvm %s -o %t.pattern.og.ll
// RUN: FileCheck --input-file=%t.pattern.og.ll %s --check-prefixes=LLVM-COMMON,LLVM-PATTERN,OGCG-PATTERN --implicit-check-not=" undef"
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -fclangir -ftrivial-auto-var-init=zero -ftrivial-auto-var-init-max-size=16 -emit-llvm %s -o %t.max.ll
// RUN: FileCheck --input-file=%t.max.ll %s --check-prefix=MAX16
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fdeclspec -ftrivial-auto-var-init=zero -ftrivial-auto-var-init-max-size=16 -emit-llvm %s -o %t.max.og.ll
// RUN: FileCheck --input-file=%t.max.og.ll %s --check-prefix=MAX16
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -ftrivial-auto-var-init=zero -ftrivial-auto-var-init-stop-after=1 -DSTOP_AFTER_TEST -emit-llvm %s -o %t.stop.ll 2>&1 | FileCheck %s --check-prefix=STOP-WARN
// RUN: FileCheck --input-file=%t.stop.ll %s --check-prefix=STOP1
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ftrivial-auto-var-init=zero -ftrivial-auto-var-init-stop-after=1 -DSTOP_AFTER_TEST -emit-llvm %s -o %t.stop.og.ll 2>&1 | FileCheck %s --check-prefix=STOP-WARN
// RUN: FileCheck --input-file=%t.stop.og.ll %s --check-prefix=STOP1
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -ftrivial-auto-var-init=zero -ftrivial-auto-var-init-max-size=16 -ftrivial-auto-var-init-stop-after=1 -DSTOP_MAX_TEST -emit-llvm %s -o %t.stopmax.ll
// RUN: FileCheck --input-file=%t.stopmax.ll %s --check-prefix=STOPMAX
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -ftrivial-auto-var-init=zero -ftrivial-auto-var-init-max-size=16 -ftrivial-auto-var-init-stop-after=1 -DSTOP_MAX_TEST -emit-llvm %s -o %t.stopmax.og.ll
// RUN: FileCheck --input-file=%t.stopmax.og.ll %s --check-prefix=STOPMAX

#ifdef STOP_AFTER_TEST
extern "C" void use_int(int *);
extern "C" void test_stop_after() {
  int a;
  int b;
  use_int(&a);
  use_int(&b);
}
// STOP-WARN: warning: -ftrivial-auto-var-init-stop-after=1 has been enabled to limit the number of times ftrivial-auto-var-init=zero gets applied
// STOP1-LABEL: define{{.*}} void @test_stop_after()
// STOP1: store i32 0, ptr %{{.+}}, align 4
// STOP1-NOT: store i32 0, ptr %{{.+}}, align 4
// STOP1: call void @use_int
#elif defined(STOP_MAX_TEST)
extern "C" void use(void *);
extern "C" void test_stop_after_max_size() {
  char big[32];
  int small;
  use(big);
  use(&small);
}
// STOPMAX-LABEL: define{{.*}} void @test_stop_after_max_size()
// STOPMAX-NOT: llvm.memset
// STOPMAX-NOT: store i32 0
// STOPMAX: call void @use
#else

// OGCG-PATTERN-DAG: @__const.test_struct_pad.p = private unnamed_addr constant { i8, [3 x i8], i32 } { i8 -86, [3 x i8] c"\AA\AA\AA", i32 -1431655766 }, align 4
// OGCG-PATTERN-DAG: @__const.test_struct_mix.m = private unnamed_addr constant %struct.Mix { i32 -1431655766, float -nan(0x3FFFFF) }, align 4
// OGCG-PATTERN-DAG: @__const.test_union_fp.u = private unnamed_addr constant %union.FloatInt { float -nan(0x3FFFFF) }, align 4
// OGCG-PATTERN-DAG: @__const.test_array_uninit.a = private unnamed_addr constant [4 x i32] [i32 -1431655766, i32 -1431655766, i32 -1431655766, i32 -1431655766], align 16
// OGCG-PATTERN-DAG: @__const.test_vla.vla = private unnamed_addr constant i32 -1431655766, align 4
// OGCG-PATTERN-DAG: @__const.test_vla_mix.vla = private unnamed_addr constant %struct.Mix { i32 -1431655766, float -nan(0x3FFFFF) }, align 4

extern "C" {

void use(void *);
int get_int(int);

struct Pad {
  char c;
  int i;
};

struct Mix {
  int i;
  float f;
};

union FloatInt {
  float f;
  int i;
};

struct __declspec(no_init_all) NoInitType {
  int x;
};

// CIR-COMMON-LABEL: cir.func{{.*}} @test_scalar_int()
// CIR-ZERO: %[[X:.*]] = cir.alloca "x" align(4) : !cir.ptr<!s32i>
// CIR-ZERO: %[[Z:.*]] = cir.const #cir.int<0> : !s32i
// CIR-ZERO: cir.store{{.*}} %[[Z]], %[[X]]
// CIR-PATTERN: %[[X:.*]] = cir.alloca "x" align(4) : !cir.ptr<!s32i>
// CIR-PATTERN: %[[P:.*]] = cir.const #cir.int<-1431655766> : !s32i
// CIR-PATTERN: cir.store{{.*}} %[[P]], %[[X]]
// LLVM-COMMON-LABEL: define{{.*}} void @test_scalar_int()
// LLVM-ZERO: store i32 0, ptr %{{.+}}, align 4
// LLVM-PATTERN: store i32 -1431655766, ptr %{{.+}}, align 4
void test_scalar_int() {
  int x;
  use(&x);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_scalar_short()
// CIR-ZERO: %[[S:.*]] = cir.alloca "s" align(2) : !cir.ptr<!s16i>
// CIR-ZERO: %[[Z:.*]] = cir.const #cir.int<0> : !s16i
// CIR-ZERO: cir.store{{.*}} %[[Z]], %[[S]]
// CIR-PATTERN: %[[S:.*]] = cir.alloca "s" align(2) : !cir.ptr<!s16i>
// CIR-PATTERN: %[[P:.*]] = cir.const #cir.int<-21846> : !s16i
// CIR-PATTERN: cir.store{{.*}} %[[P]], %[[S]]
// LLVM-COMMON-LABEL: define{{.*}} void @test_scalar_short()
// LLVM-ZERO: store i16 0, ptr %{{.+}}, align 2
// LLVM-PATTERN: store i16 -21846, ptr %{{.+}}, align 2
void test_scalar_short() {
  short s;
  use(&s);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_scalar_bool()
// CIR-ZERO: %[[Z:.*]] = cir.const #false
// CIR-ZERO: cir.store{{.*}} %[[Z]], %{{.+}}
// CIR-PATTERN: %[[P:.*]] = cir.const #cir.int<170> : !u8i
// CIR-PATTERN: cir.store{{.*}} %[[P]], %{{.+}} : !u8i, !cir.ptr<!u8i>
// LLVM-COMMON-LABEL: define{{.*}} void @test_scalar_bool()
// LLVM-ZERO: store i8 0, ptr %{{.+}}, align 1
// LLVM-PATTERN: store i8 -86, ptr %{{.+}}, align 1
void test_scalar_bool() {
  bool b;
  use(&b);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_scalar_ptr()
// CIR-ZERO: %[[Z:.*]] = cir.const #cir.ptr<null> : !cir.ptr<!void>
// CIR-ZERO: cir.store{{.*}} %[[Z]], %{{.+}}
// CIR-PATTERN: %[[P:.*]] = cir.const #cir.ptr<-6148914691236517206 : i64> : !cir.ptr<!void>
// CIR-PATTERN: cir.store{{.*}} %[[P]], %{{.+}}
// LLVM-COMMON-LABEL: define{{.*}} void @test_scalar_ptr()
// LLVM-ZERO: store ptr null, ptr %{{.+}}, align 8
// LLVM-PATTERN: store ptr inttoptr (i64 -6148914691236517206 to ptr), ptr %{{.+}}, align 8
void test_scalar_ptr() {
  void *p;
  use(&p);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_scalar_float()
// CIR-ZERO: %[[Z:.*]] = cir.const #cir.fp<0.000000e+00> : !cir.float
// CIR-PATTERN: %[[P:.*]] = cir.const #cir.fp<{{.*}}> : !cir.float
// LLVM-COMMON-LABEL: define{{.*}} void @test_scalar_float()
// LLVM-ZERO: store float 0.000000e+00, ptr %{{.+}}, align 4
// LLVM-PATTERN: store float -nan(0x3FFFFF), ptr %{{.+}}, align 4
void test_scalar_float() {
  float f;
  use(&f);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_struct_pad()
// CIR-ZERO: cir.libc.memset {{.*}} bytes at {{.*}} align(4) to %{{.+}} : !cir.ptr<!void>, !u8i, !u64i
// CIR-PATTERN: cir.libc.memset {{.*}} bytes at {{.*}} align(4) to %{{.+}} : !cir.ptr<!void>, !u8i, !u64i
// LLVM-COMMON-LABEL: define{{.*}} void @test_struct_pad()
// LLVM-ZERO: call void @llvm.memset.p0.i64(ptr align 4 %{{.+}}, i8 0, i64 8, i1 false)
// CIR-LLVM-PATTERN: call void @llvm.memset.p0.i64(ptr align 4 %{{.+}}, i8 -86, i64 8, i1 false)
// OGCG-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.+}}, ptr align 4 @__const.test_struct_pad.p, i64 8, i1 false)
void test_struct_pad() {
  struct Pad p;
  use(&p);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_struct_mix()
// CIR-ZERO: cir.libc.memset {{.*}} to %{{.+}} : !cir.ptr<!void>, !u8i, !u64i
// CIR-PATTERN: cir.libc.memset {{.*}} to %{{.+}} : !cir.ptr<!void>, !u8i, !u64i
// CIR-PATTERN: cir.get_member
// CIR-PATTERN: cir.store{{.*}} : !cir.float, !cir.ptr<!cir.float>
// LLVM-COMMON-LABEL: define{{.*}} void @test_struct_mix()
// LLVM-ZERO: call void @llvm.memset.p0.i64(ptr align 4 %{{.+}}, i8 0, i64 8, i1 false)
// CIR-LLVM-PATTERN: call void @llvm.memset.p0.i64(ptr align 4 %{{.+}}, i8 -86, i64 8, i1 false)
// CIR-LLVM-PATTERN: store float -nan(0x3FFFFF), ptr %{{.+}}, align 4
// OGCG-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.+}}, ptr align 4 @__const.test_struct_mix.m, i64 8, i1 false)
void test_struct_mix() {
  struct Mix m;
  use(&m);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_union_fp()
// CIR-ZERO: cir.libc.memset {{.*}} to %{{.+}} : !cir.ptr<!void>, !u8i, !u64i
// CIR-PATTERN: cir.get_member
// CIR-PATTERN: cir.store{{.*}} : !cir.float, !cir.ptr<!cir.float>
// LLVM-COMMON-LABEL: define{{.*}} void @test_union_fp()
// LLVM-ZERO: call void @llvm.memset.p0.i64(ptr align 4 %{{.+}}, i8 0, i64 4, i1 false)
// CIR-LLVM-PATTERN: store float -nan(0x3FFFFF), ptr %{{.+}}, align 4
// OGCG-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.+}}, ptr align 4 @__const.test_union_fp.u, i64 4, i1 false)
void test_union_fp() {
  union FloatInt u;
  use(&u);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_array_uninit()
// CIR-ZERO: cir.libc.memset {{.*}} : !cir.ptr<!void>, !u8i, !u64i
// CIR-PATTERN: cir.libc.memset {{.*}} : !cir.ptr<!void>, !u8i, !u64i
// LLVM-COMMON-LABEL: define{{.*}} void @test_array_uninit()
// LLVM-ZERO: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 0, i64 16, i1 false)
// CIR-LLVM-PATTERN: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 -86, i64 16, i1 false)
// OGCG-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 16 %{{.+}}, ptr align 16 @__const.test_array_uninit.a, i64 16, i1 false)
void test_array_uninit() {
  int a[4];
  use(a);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_partial_const_agg()
// LLVM-COMMON-LABEL: define{{.*}} void @test_partial_const_agg()
// LLVM-ZERO: call void @llvm.memcpy.p0.p0.i64(ptr align 16 %{{.+}}, ptr align 16 @__const.test_partial_const_agg.a, i64 16, i1 false)
// LLVM-ZERO: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.+}}, ptr align 4 @__const.test_partial_const_agg.p, i64 8, i1 false)
// LLVM-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 16 %{{.+}}, ptr align 16 @__const.test_partial_const_agg.a, i64 16, i1 false)
// LLVM-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.+}}, ptr align 4 @__const.test_partial_const_agg.p, i64 8, i1 false)
void test_partial_const_agg() {
  int a[4] = {1};
  struct Pad p = {'a'};
  use(a);
  use(&p);
}

// LLVM-COMMON-LABEL: define{{.*}} void @test_nonconst_scalar()
// LLVM-ZERO-NOT: store i32 0, ptr
// LLVM-ZERO: call i32 @get_int(i32 noundef 2)
// LLVM-PATTERN-NOT: store i32 -1431655766, ptr
// LLVM-PATTERN: call i32 @get_int(i32 noundef 2)
void test_nonconst_scalar() {
  int x = get_int(2);
  use(&x);
}

// LLVM-COMMON-LABEL: define{{.*}} void @test_nonconst_self_scalar()
// LLVM-ZERO: store i32 0, ptr %{{.+}}, align 4
// LLVM-ZERO: call i32 @get_int
// LLVM-PATTERN: store i32 -1431655766, ptr %{{.+}}, align 4
// LLVM-PATTERN: call i32 @get_int
void test_nonconst_self_scalar() {
  int self = get_int(self);
  use(&self);
}

// LLVM-COMMON-LABEL: define{{.*}} void @test_opt_out()
// LLVM-ZERO-NOT: store i32 0
// LLVM-ZERO-NOT: llvm.memset
// LLVM-PATTERN-NOT: store i32 -1431655766
// LLVM-PATTERN-NOT: llvm.memset
void test_opt_out() {
  [[clang::uninitialized]] int a;
  struct NoInitType b;
  use(&a);
  use(&b);
}

// LLVM-COMMON-LABEL: define{{.*}} void @test_no_init_all_fn()
// LLVM-ZERO-NOT: store i32 0
// LLVM-PATTERN-NOT: store i32 -1431655766
void __declspec(no_init_all) test_no_init_all_fn() {
  int a;
  use(&a);
}

// LLVM-COMMON-LABEL: define{{.*}} void @test_vla(
// LLVM-ZERO: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 0, i64 %{{.+}}, i1 false)
// CIR-LLVM-PATTERN: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 -86, i64 %{{.+}}, i1 false)
// OGCG-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 4 %{{.+}}, ptr align 4 @__const.test_vla.vla, i64 4, i1 false)
void test_vla(unsigned n) {
  int vla[n];
  use(vla);
}

// CIR-COMMON-LABEL: cir.func{{.*}} @test_vla_mix(
// CIR-PATTERN: cir.alloca "autoinit.cur"
// CIR-PATTERN: cir.while
// CIR-PATTERN: cir.store{{.*}} : !cir.float, !cir.ptr<!cir.float>
// LLVM-COMMON-LABEL: define{{.*}} void @test_vla_mix(
// LLVM-ZERO: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 0, i64 %{{.+}}, i1 false)
// CIR-LLVM-PATTERN: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 -86, i64 %{{.+}}, i1 false)
// CIR-LLVM-PATTERN: store float -nan(0x3FFFFF), ptr %{{.+}}, align 4
// OGCG-PATTERN: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %{{.+}}, ptr align 4 @__const.test_vla_mix.vla, i64 8, i1 false)
void test_vla_mix(unsigned n) {
  struct Mix vla[n];
  use(vla);
}

// MAX16-LABEL: define{{.*}} void @test_max_size()
// MAX16: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 0, i64 16, i1 false)
// MAX16-NOT: call void @llvm.memset.p0.i64(ptr align 16 %{{.+}}, i8 0, i64 32, i1 false)
// MAX16: ret void
void test_max_size() {
  int small[4];
  int large[8];
  use(small);
  use(large);
}

} // extern "C"

#endif // STOP_AFTER_TEST
