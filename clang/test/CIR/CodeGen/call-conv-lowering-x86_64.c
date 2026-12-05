// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fclangir-call-conv-lowering -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -fclangir-call-conv-lowering -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-CIR --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,LLVM-OGCG --input-file=%t.ll %s

// Anonymous record aliases are numbered in the order they are printed, so
// capture each one rather than naming it.
// CIR-DAG: ![[X87PAIR:rec_anon_struct[0-9]*]] = !cir.struct<{data !cir.f80, data !cir.f80}>
// CIR-DAG: ![[I64PAIR:rec_anon_struct[0-9]*]] = !cir.struct<{data !u64i, data !u64i}>
// CIR-DAG: ![[F64PAIR:rec_anon_struct[0-9]*]] = !cir.struct<{data !cir.double, data !cir.double}>
// CIR-DAG: ![[F32X2PAIR:rec_anon_struct[0-9]*]] = !cir.struct<{data !cir.vector<2 x !cir.float>, data !cir.vector<2 x !cir.float>}>
// CIR-DAG: ![[I64PTR:rec_anon_struct[0-9]*]] = !cir.struct<{data !u64i, data !cir.ptr<!void>}>
// CIR-DAG: ![[I64I32:rec_anon_struct[0-9]*]] = !cir.struct<{data !u64i, data !s32i}>

typedef struct { int x; int y; } Pair2;
typedef struct { long a; long b; } Pair16;
typedef struct { long a, b, c, d; } Big;
typedef struct { long a; double b; } IntSSE;
typedef struct { double a; double b; } SSE2;
typedef struct { } Empty;
typedef union { int i; float f; } UIntFloat;
typedef union { float f; float g; } UFloats;
typedef union { int i; char c[8]; } UNarrowStorage;
typedef union { char c[32]; } UBig;
typedef union { char c[32]; } __attribute__((aligned(32))) UBigOverAligned;

// Narrow signed integer sign-extended in a register.
signed char ext_schar(signed char c) { return c; }

// CIR: cir.func {{.*}}@ext_schar(%arg0: !s8i {llvm.noundef}{{.*}}) -> !s8i
// LLVM: define dso_local i8 @ext_schar(i8 noundef %{{.+}})

// Narrow unsigned integer zero-extended in a register.
unsigned char ext_uchar(unsigned char c) { return c; }

// CIR: cir.func {{.*}}@ext_uchar(%arg0: !u8i {llvm.noundef}{{.*}}) -> !u8i
// LLVM: define dso_local i8 @ext_uchar(i8 noundef %{{.+}})

// The caller extends a narrow integer argument, but the callee does not get to
// assume that it did, so only the call site carries signext/zeroext.
int call_ext(signed char c, unsigned char uc) {
  return ext_schar(c) + ext_uchar(uc);
}

// CIR-LABEL: cir.func {{.*}}@call_ext(%arg0: !s8i {llvm.noundef}{{.*}}, %arg1: !u8i {llvm.noundef}{{.*}}) -> !s32i
// CIR: cir.call @ext_schar(%{{.+}}) : (!s8i {llvm.noundef, llvm.signext}) -> !s8i
// CIR: cir.call @ext_uchar(%{{.+}}) : (!u8i {llvm.noundef, llvm.zeroext}) -> !u8i
// LLVM-LABEL: define dso_local i32 @call_ext(i8 noundef %{{.+}}, i8 noundef %{{.+}})
// LLVM: call i8 @ext_schar(i8 noundef signext %{{.+}})
// LLVM: call i8 @ext_uchar(i8 noundef zeroext %{{.+}})

// Floating-point scalar passed/returned in an SSE register.
double sse_double(double d) { return d; }

// CIR: cir.func {{.*}}@sse_double(%arg0: !cir.double {{.*}}) -> !cir.double
// LLVM: define dso_local double @sse_double(double noundef %{{.+}})

// Two-int struct returned in a single INTEGER eightbyte -> i64.
Pair2 ret_pair2(int a) { Pair2 p = {a, a}; return p; }

// CIR: cir.func {{.*}}@ret_pair2(%arg0: !s32i {{.*}}) -> !u64i
// LLVM: define dso_local i64 @ret_pair2(i32 noundef %{{.+}})
// LLVM:        %[[P:.*]] = alloca %struct.Pair2, align 4
// LLVM-CIR:    %[[Y:.*]] = getelementptr inbounds nuw %struct.Pair2, ptr %[[P]], i32 0, i32 1
// LLVM-OGCG:   %[[Y:.*]] = getelementptr inbounds nuw i8, ptr %[[P]], i64 4
// LLVM:        store i32 %{{.*}}, ptr %[[Y]], align 4
// LLVM-NEXT:   %[[RES:.*]] = load i64, ptr %[[P]], align 4
// LLVM-NEXT:   ret i64 %[[RES]]

// 16-byte struct flattened into two integer registers.
void take_pair16(Pair16 p) { (void)p; }

// CIR: cir.func {{.*}}@take_pair16(%arg0: !s64i{{.*}}, %arg1: !s64i{{.*}})
// LLVM: define dso_local void @take_pair16(i64 %{{.+}}, i64 %{{.+}})

// Struct split into one INTEGER and one SSE eightbyte.
void take_int_sse(IntSSE s) { (void)s; }

// CIR: cir.func {{.*}}@take_int_sse(%arg0: !s64i{{.*}}, %arg1: !cir.double{{.*}})
// LLVM: define dso_local void @take_int_sse(i64 %{{.+}}, double %{{.+}})

// Struct split into two SSE eightbytes.
void take_sse2(SSE2 s) { (void)s; }

// CIR: cir.func {{.*}}@take_sse2(%arg0: !cir.double{{.*}}, %arg1: !cir.double{{.*}})
// LLVM: define dso_local void @take_sse2(double %{{.+}}, double %{{.+}})

// Empty struct argument is ignored -- dropped from the signature entirely.
void take_empty(Empty e) { (void)e; }

// CIR: cir.func {{.*}}@take_empty()
// LLVM: define dso_local void @take_empty()

// Empty struct return is ignored -- the function returns void.
Empty ret_empty(void) { Empty e; return e; }

// CIR: cir.func {{.*}}@ret_empty()
// LLVM: define dso_local void @ret_empty()

// Large struct returned indirectly via sret.
Big ret_big(void) { Big b = {1, 2, 3, 4}; return b; }

// CIR: cir.func {{.*}}@ret_big(%arg0: !cir.ptr<!rec_Big> {{.*}}llvm.sret = !rec_Big{{.*}})
// LLVM: define dso_local void @ret_big(ptr dead_on_unwind noalias writable sret(%struct.Big) align 8 %{{.+}})

// Large struct passed byval.
void take_big(Big b) { (void)b; }

// CIR: cir.func {{.*}}@take_big(%arg0: !cir.ptr<!rec_Big> {{.*}}llvm.byval = !rec_Big{{.*}})
// LLVM: define dso_local void @take_big(ptr noundef byval(%struct.Big) align 8 %{{.+}})

// Union members all start at offset zero, so a 4-byte union takes one INTEGER
// eightbyte and coerces to i32.
void take_union(UIntFloat u) { (void)u; }

// CIR: cir.func {{.*}}@take_union(%arg0: !s32i{{.*}})
// LLVM: define dso_local void @take_union(i32 %{{.+}})

// A union of floats classifies SSE, so it coerces to a float register.
void take_union_floats(UFloats u) { (void)u; }

// CIR: cir.func {{.*}}@take_union_floats(%arg0: !cir.float{{.*}})
// LLVM: define dso_local void @take_union_floats(float %{{.+}})

// The union's highest-aligned member is the 4-byte int, but its size comes
// from the 8-byte array, and the eightbyte is sized from the union.
void take_union_narrow_storage(UNarrowStorage u) { (void)u; }

// CIR: cir.func {{.*}}@take_union_narrow_storage(%arg0: !u64i{{.*}})
// LLVM: define dso_local void @take_union_narrow_storage(i64 %{{.+}})

// A coerced union return round-trips through the coercion type.
UIntFloat ret_union(int a) { UIntFloat u; u.i = a; return u; }

// CIR: cir.func {{.*}}@ret_union(%arg0: !s32i {{.*}}) -> !s32i
// LLVM: define dso_local i32 @ret_union(i32 noundef %{{.+}})

// The pair fits the union, so it is read in place, with y.b (padding in x).
struct IntPtr { int a; void *p; };
struct IntIntPtr { int a, b; void *p; };
typedef union { struct IntPtr x; struct IntIntPtr y; } UPadded;
UPadded ret_union_padded(int b) {
  UPadded u;
  u.y.a = 1;
  u.y.b = b;
  u.y.p = 0;
  return u;
}

// CIR: cir.func {{.*}}@ret_union_padded(%arg0: !s32i {llvm.noundef}{{.*}}) -> ![[I64PTR]]
// CIR:   %[[U:.+]] = cir.alloca "" align(8) return_slot : !cir.ptr<!rec_UPadded>
// CIR:   %[[P:.+]] = cir.get_member %{{.+}}[2] {name = "p"} : !cir.ptr<!rec_IntIntPtr> -> !cir.ptr<!cir.ptr<!void>>
// CIR-NEXT:   cir.store align(8) %{{.+}}, %[[P]] : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// CIR-NEXT:   %[[VIEW:.+]] = cir.cast bitcast %[[U]] : !cir.ptr<!rec_UPadded> -> !cir.ptr<![[I64PTR]]>
// CIR-NEXT:   %[[RET:.+]] = cir.load align(8) %[[VIEW]] : !cir.ptr<![[I64PTR]]>, ![[I64PTR]]
// CIR-NEXT:   cir.return %[[RET]] : ![[I64PTR]]

// LLVM: define dso_local { i64, ptr } @ret_union_padded(i32 noundef %{{.+}})
// LLVM-CIR:  %[[B:.+]] = getelementptr inbounds nuw %struct.IntIntPtr, ptr %[[U:.+]], i32 0, i32 1
// LLVM-OGCG: %[[B:.+]] = getelementptr inbounds nuw i8, ptr %[[U:.+]], i64 4
// LLVM-NEXT:   store i32 %{{.+}}, ptr %[[B]], align 4
// LLVM-CIR:  %[[P:.+]] = getelementptr inbounds nuw %struct.IntIntPtr, ptr %[[U]], i32 0, i32 2
// LLVM-OGCG: %[[P:.+]] = getelementptr inbounds nuw i8, ptr %[[U]], i64 8
// LLVM-NEXT:   store ptr null, ptr %[[P]], align 8
// LLVM-CIR-NEXT:   %[[RET:.+]] = load { i64, ptr }, ptr %[[U]], align 8
// LLVM-OGCG-NEXT:  %[[DIVE:.+]] = getelementptr inbounds nuw i8, ptr %[[U]], i64 0
// LLVM-OGCG-NEXT:  %[[RET:.+]] = load { i64, ptr }, ptr %[[DIVE]], align 8
// LLVM-NEXT:   ret { i64, ptr } %[[RET]]

// The pair is wider than the union, so the union's bytes are copied first.
struct CharIntInt { char a; int b, c; };
struct TwoChars { char a, b; };
typedef union { struct CharIntInt s; struct TwoChars p; } UBytes12;
UBytes12 ret_union_bytes(char c) {
  UBytes12 u;
  u.s.a = 0;
  u.s.b = 0;
  u.s.c = 0;
  u.p.b = c;
  return u;
}

// CIR: cir.func {{.*}}@ret_union_bytes(%arg0: !s8i {llvm.noundef}{{.*}}) -> ![[I64I32]]
// CIR:   %[[SLOT:.+]] = cir.alloca "coerce" align(8) : !cir.ptr<![[I64I32]]>
// CIR:   %[[U:.+]] = cir.alloca "" align(4) return_slot : !cir.ptr<!rec_UBytes12>
// CIR:   %[[SLOT_U:.+]] = cir.cast bitcast %[[SLOT]] : !cir.ptr<![[I64I32]]> -> !cir.ptr<!rec_UBytes12>
// CIR-NEXT:   cir.copy %[[U]] align(4) to %[[SLOT_U]] align(8) : !cir.ptr<!rec_UBytes12>
// CIR-NEXT:   %[[RET:.+]] = cir.load align(8) %[[SLOT]] : !cir.ptr<![[I64I32]]>, ![[I64I32]]
// CIR-NEXT:   cir.return %[[RET]] : ![[I64I32]]

// LLVM: define dso_local { i64, i32 } @ret_union_bytes(i8 noundef %{{.+}})
// LLVM-CIR:  getelementptr inbounds nuw %struct.CharIntInt, ptr %[[U:.+]], i32 0, i32 0
// LLVM-OGCG: getelementptr inbounds nuw i8, ptr %[[U:.+]], i64 0
// LLVM-CIR:  %[[B1:.+]] = getelementptr inbounds nuw %struct.TwoChars, ptr %[[U]], i32 0, i32 1
// LLVM-OGCG: %[[B1:.+]] = getelementptr inbounds nuw i8, ptr %[[U]], i64 1
// LLVM-NEXT:   store i8 %{{.+}}, ptr %[[B1]], align 1
// LLVM-CIR-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr align 8 %[[C:.+]], ptr align 4 %[[U]], i64 12, i1 false)
// LLVM-OGCG-NEXT:  %[[DIVE:.+]] = getelementptr inbounds nuw i8, ptr %[[U]], i64 0
// LLVM-OGCG-NEXT:  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %[[C:.+]], ptr align 4 %[[DIVE]], i64 12, i1 false)
// LLVM-NEXT:   %[[RET:.+]] = load { i64, i32 }, ptr %[[C]], align 8
// LLVM-NEXT:   ret { i64, i32 } %[[RET]]

// A union too large for registers is passed byval.
void take_union_big(UBig u) { (void)u; }

// CIR: cir.func {{.*}}@take_union_big(%arg0: !cir.ptr<!rec_UBig> {{.*}}llvm.byval = !rec_UBig{{.*}})
// LLVM: define dso_local void @take_union_big(ptr noundef byval(%union.UBig) align 8 %{{.+}})

// The byval alignment follows the union's declared alignment, not the alignment
// its members imply, which is 1 here.
void take_union_big_over_aligned(UBigOverAligned u) { (void)u; }

// CIR: cir.func {{.*}}@take_union_big_over_aligned(%arg0: !cir.ptr<!rec_UBigOverAligned> {{.*}}llvm.align = 32 : i64{{.*}}llvm.byval = !rec_UBigOverAligned{{.*}})
// LLVM: define dso_local void @take_union_big_over_aligned(ptr noundef byval(%union.UBigOverAligned) align 32 %{{.+}})

void call_union(UIntFloat u) { take_union(u); }

// CIR: cir.func {{.*}}@call_union(%arg0: !s32i
// CIR:   cir.call @take_union(%{{.+}}) : (!s32i) -> ()
// LLVM: define dso_local void @call_union(i32 %{{.+}})
// LLVM:   call void @take_union(i32 %{{.+}})

void call_union_big_over_aligned(UBigOverAligned u) {
  take_union_big_over_aligned(u);
}

// CIR: cir.func {{.*}}@call_union_big_over_aligned(%arg0: !cir.ptr<!rec_UBigOverAligned> {{.*}}llvm.align = 32 : i64{{.*}})
// CIR:   cir.call @take_union_big_over_aligned(%{{.+}}) : (!cir.ptr<!rec_UBigOverAligned> {{.*}}llvm.align = 32 : i64{{.*}}) -> ()
// LLVM: define dso_local void @call_union_big_over_aligned(ptr noundef byval(%union.UBigOverAligned) align 32 %{{.+}})
// LLVM-CIR:   alloca %union.UBigOverAligned, align 32
// LLVM: call void @take_union_big_over_aligned(ptr noundef byval(%union.UBigOverAligned) align 32 %{{.+}})

// The declared alignment reaches the sret slot of an indirect return too, not
// just a byval argument.
UBigOverAligned ret_union_big_over_aligned(void);
void call_ret_union_big_over_aligned(void) { (void)ret_union_big_over_aligned(); }

// CIR: cir.func {{.*}}@ret_union_big_over_aligned(!cir.ptr<!rec_UBigOverAligned> {{.*}}llvm.align = 32 : i64{{.*}}llvm.sret = !rec_UBigOverAligned{{.*}})
// LLVM: declare void @ret_union_big_over_aligned(ptr dead_on_unwind writable sret(%union.UBigOverAligned) align 32)

// The same declared-alignment source feeds an over-aligned struct, since
// mapCIRType's alignment lookup is on the shared record path, not a
// union-specific one.
typedef struct { char c[32]; } __attribute__((aligned(32))) SOverAligned;
void take_struct_over_aligned(SOverAligned s) { (void)s; }

// CIR: cir.func {{.*}}@take_struct_over_aligned(%arg0: !cir.ptr<!rec_SOverAligned> {{.*}}llvm.align = 32 : i64{{.*}}llvm.byval = !rec_SOverAligned{{.*}})
// LLVM: define dso_local void @take_struct_over_aligned(ptr noundef byval(%struct.SOverAligned) align 32 %{{.+}})

// A half occupies one SSE eightbyte.
_Float16 sse_half(_Float16 h) { return h; }

// CIR: cir.func {{.*}}@sse_half(%arg0: !cir.f16 {{.*}}) -> !cir.f16
// LLVM: define dso_local half @sse_half(half noundef %{{.+}})

// So does a bfloat.
__bf16 sse_bfloat(__bf16 b) { return b; }

// CIR: cir.func {{.*}}@sse_bfloat(%arg0: !cir.bf16 {{.*}}) -> !cir.bf16
// LLVM: define dso_local bfloat @sse_bfloat(bfloat noundef %{{.+}})

// __float128 spans an SSE/SSEUP pair, which is still one register pair.
__float128 sse_quad(__float128 q) { return q; }

// CIR: cir.func {{.*}}@sse_quad(%arg0: !cir.f128 {{.*}}) -> !cir.f128
// LLVM: define dso_local fp128 @sse_quad(fp128 noundef %{{.+}})

// x87 long double is the X87/X87UP pair, returned in st0.
long double x87_long_double(long double l) { return l; }

// CIR: cir.func {{.*}}@x87_long_double(%arg0: !cir.long_double<!cir.f80> {{.*}}) -> !cir.long_double<!cir.f80>
// LLVM: define dso_local x86_fp80 @x87_long_double(x86_fp80 noundef %{{.+}})

// Wrapping the long double in a struct merges the eightbytes to MEMORY, so
// the argument becomes byval while the return still comes back in st0.
typedef struct { long double l; } SLongDouble;
SLongDouble ret_long_double_struct(SLongDouble s) { return s; }

// CIR: cir.func {{.*}}@ret_long_double_struct(%arg0: !cir.ptr<!rec_SLongDouble> {{.*}}llvm.byval = !rec_SLongDouble{{.*}}) -> !cir.f80
// LLVM: define dso_local x86_fp80 @ret_long_double_struct(ptr noundef byval(%struct.SLongDouble) align 16 %{{.+}})

// A union holding a long double is accepted because the long double spans the
// union's declared size.
typedef union { long double l; int i; } ULongDouble;
void take_union_long_double(ULongDouble u) { (void)u; }

// CIR: cir.func {{.*}}@take_union_long_double(%arg0: !cir.ptr<!rec_ULongDouble> {{.*}}llvm.byval = !rec_ULongDouble{{.*}})
// LLVM: define dso_local void @take_union_long_double(ptr noundef byval(%union.ULongDouble) align 16 %{{.+}})

// A _Complex of quads exceeds two eightbytes and goes to memory both ways, so
// the sret and byval pointees here are a _Complex rather than a record.
_Complex __float128 complex_quad(_Complex __float128 z) { return z; }

// CIR: cir.func {{.*}}@complex_quad(%arg0: !cir.ptr<!cir.complex<!cir.f128>> {{.*}}llvm.sret = !cir.complex<!cir.f128>{{.*}}, %arg1: !cir.ptr<!cir.complex<!cir.f128>> {{.*}}llvm.byval = !cir.complex<!cir.f128>{{.*}})
// LLVM: define dso_local void @complex_quad(ptr dead_on_unwind noalias writable sret({ fp128, fp128 }) align 16 %{{[^,)]+}}, ptr noundef byval({ fp128, fp128 }) align 16 %{{[^,)]+}})

// Both halves of a _Complex float share one SSE eightbyte, so it coerces to
// the two-element vector that eightbyte holds.
_Complex float complex_float(_Complex float c) { return c; }

// CIR: cir.func {{.*}}@complex_float(%arg0: !cir.vector<2 x !cir.float> {{.*}}) -> !cir.vector<2 x !cir.float>
// LLVM: define dso_local <2 x float> @complex_float(<2 x float> noundef %{{.+}})

// _Complex double needs two SSE eightbytes, so it flattens into a pair.
_Complex double complex_double(_Complex double c) { return c; }

// CIR: cir.func {{.*}}@complex_double(%arg0: !cir.double {llvm.noundef} loc({{.+}}), %arg1: !cir.double {llvm.noundef} loc({{.+}})) -> ![[F64PAIR]]
// LLVM: define dso_local { double, double } @complex_double(double noundef %{{[^,)]+}}, double noundef %{{[^,)]+}})

// A _Complex of integers packs both halves into one INTEGER eightbyte.
_Complex int complex_int(_Complex int c) { return c; }

// CIR: cir.func {{.*}}@complex_int(%arg0: !u64i {{.*}}) -> !u64i
// LLVM: define dso_local i64 @complex_int(i64 noundef %{{.+}})

// COMPLEX_X87 passes in memory and returns as the st0/st1 pair.
_Complex long double complex_long_double(_Complex long double c) { return c; }

// CIR: cir.func {{.*}}@complex_long_double(%arg0: !cir.ptr<!cir.complex<!cir.long_double<!cir.f80>>> {{.*}}llvm.byval = !cir.complex<!cir.long_double<!cir.f80>>{{.*}}) -> ![[X87PAIR]]
// LLVM: define dso_local { x86_fp80, x86_fp80 } @complex_long_double(ptr noundef byval({ x86_fp80, x86_fp80 }) align 16 %{{.+}})

// A _Complex of 16-bit floats fits one eightbyte, so it coerces to the
// two-element vector of that format.
_Complex _Float16 complex_half(_Complex _Float16 c) { return c; }

// CIR: cir.func {{.*}}@complex_half(%arg0: !cir.vector<2 x !cir.f16> {{.*}}) -> !cir.vector<2 x !cir.f16>
// LLVM: define dso_local <2 x half> @complex_half(<2 x half> noundef %{{[^,)]+}})

// A _Complex of 64-bit integers spans two INTEGER eightbytes, so it flattens
// into a register pair instead of coercing to one value.
_Complex long long complex_longlong(_Complex long long c) { return c; }

// CIR: cir.func {{.*}}@complex_longlong(%arg0: !u64i {llvm.noundef} loc({{.+}}), %arg1: !u64i {llvm.noundef} loc({{.+}})) -> ![[I64PAIR]]
// LLVM: define dso_local { i64, i64 } @complex_longlong(i64 noundef %{{[^,)]+}}, i64 noundef %{{[^,)]+}})

// A 128-bit vector fills one xmm register and passes in its own type.
typedef float v4f __attribute__((vector_size(16)));
v4f vector128(v4f v) { return v; }

// CIR: cir.func {{.*}}@vector128(%arg0: !cir.vector<4 x !cir.float> {{.*}}) -> !cir.vector<4 x !cir.float>
// LLVM: define dso_local <4 x float> @vector128(<4 x float> noundef %{{[^,)]+}})

// The classifier does not look inside a vector when picking the type for an SSE
// eightbyte, so a 64-bit vector coerces to double rather than to a two-element
// vector.
typedef float v2f __attribute__((vector_size(8)));
v2f vector64(v2f v) { return v; }

// CIR: cir.func {{.*}}@vector64(%arg0: !cir.double {{.*}}) -> !cir.double
// LLVM: define dso_local double @vector64(double noundef %{{[^,)]+}})

// A vector at or below 32 bits classifies INTEGER, so it passes as the integer
// covering it rather than in an xmm register.
typedef int v1i __attribute__((vector_size(4)));
v1i vector32(v1i v) { return v; }

// CIR: cir.func {{.*}}@vector32(%arg0: !u32i {{.*}}) -> !u32i
// LLVM: define dso_local i32 @vector32(i32 noundef %{{[^,)]+}})

// An eightbyte holding a 16-bit float vector coerces to double, the same as
// any other all-float eightbyte, but at 128 bits the format is preserved.
typedef _Float16 v4h __attribute__((ext_vector_type(4)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
void take_v4h(v4h v) { (void)v; }
void take_v8h(v8h v) { (void)v; }

// CIR: cir.func {{.*}}@take_v4h(%arg0: !cir.double{{.*}})
// CIR: cir.func {{.*}}@take_v8h(%arg0: !cir.vector<8 x !cir.f16>{{.*}})
// LLVM: define dso_local void @take_v4h(double noundef %{{[^,)]+}})
// LLVM: define dso_local void @take_v8h(<8 x half> noundef %{{[^,)]+}})

typedef __bf16 v4bf __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
void take_v4bf(v4bf v) { (void)v; }
void take_v8bf(v8bf v) { (void)v; }

// CIR: cir.func {{.*}}@take_v4bf(%arg0: !cir.double{{.*}})
// CIR: cir.func {{.*}}@take_v8bf(%arg0: !cir.vector<8 x !cir.bf16>{{.*}})
// LLVM: define dso_local void @take_v4bf(double noundef %{{[^,)]+}})
// LLVM: define dso_local void @take_v8bf(<8 x bfloat> noundef %{{[^,)]+}})

// An integer element narrower than an eightbyte does not change the rule: the
// eightbyte is what gets classified, and here it is SSE.
typedef char v8c __attribute__((ext_vector_type(8)));
void take_v8c(v8c v) { (void)v; }

// CIR: cir.func {{.*}}@take_v8c(%arg0: !cir.double{{.*}})
// LLVM: define dso_local void @take_v8c(double noundef %{{[^,)]+}})

// A vector of a 64-bit element keeps its own type, and a one-element vector of
// __int128 coerces to the pair of eightbytes it occupies.
typedef double v2d __attribute__((vector_size(16)));
void take_v2d(v2d v) { (void)v; }

// CIR: cir.func {{.*}}@take_v2d(%arg0: !cir.vector<2 x !cir.double>{{.*}})
// LLVM: define dso_local void @take_v2d(<2 x double> noundef %{{[^,)]+}})

typedef __int128 v1i128 __attribute__((vector_size(16)));
void take_v1i128(v1i128 v) { (void)v; }

// CIR: cir.func {{.*}}@take_v1i128(%arg0: !cir.vector<2 x !u64i>{{.*}})
// LLVM: define dso_local void @take_v1i128(<2 x i64> noundef %{{[^,)]+}})

// gcc passes a one-element vector of a 64-bit float in memory.  Its byval
// alignment is the greater of the vector's own alignment and 8.
typedef double v1d __attribute__((vector_size(8)));
void take_v1d(v1d v) { (void)v; }

// CIR: cir.func {{.*}}@take_v1d(%arg0: !cir.ptr<!cir.vector<1 x !cir.double>> {{.*}}llvm.align = 8 : i64{{.*}}llvm.byval = !cir.vector<1 x !cir.double>{{.*}})
// LLVM: define dso_local void @take_v1d(ptr noundef byval(<1 x double>) align 8 %{{[^,)]+}})

// A _Complex reaches the classifier as a record member too, not just on its
// own, so these cover the field walk rather than the top-level mapping.
typedef struct { _Complex float c; } WrapComplexFloat;
void take_wrap_complex_float(WrapComplexFloat s) { (void)s; }

// CIR: cir.func {{.*}}@take_wrap_complex_float(%arg0: !cir.vector<2 x !cir.float>{{.*}})
// LLVM: define dso_local void @take_wrap_complex_float(<2 x float> %{{[^,)]+}})

typedef struct { _Complex double c; } WrapComplexDouble;
void take_wrap_complex_double(WrapComplexDouble s) { (void)s; }

// CIR: cir.func {{.*}}@take_wrap_complex_double(%arg0: !cir.double{{.*}}, %arg1: !cir.double{{.*}})
// LLVM: define dso_local void @take_wrap_complex_double(double %{{[^,)]+}}, double %{{[^,)]+}})

// An all-float aggregate's SSE eightbyte coerces to a vector.
typedef struct { float x, y; } TwoFloats;
TwoFloats two_floats(TwoFloats s) { return s; }

// CIR: cir.func {{.*}}@two_floats(%arg0: !cir.vector<2 x !cir.float> {{.*}}) -> !cir.vector<2 x !cir.float>
// LLVM: define dso_local <2 x float> @two_floats(<2 x float> %{{[^,)]+}})
// LLVM:        call void @llvm.memcpy.p0.p0.i64(ptr align 4 %[[RET:.*]], ptr align 4 %{{.+}}, i64 8, i1 false)
// LLVM-NEXT:   %[[RES:.*]] = load <2 x float>, ptr %[[RET]], align 4
// LLVM-NEXT:   ret <2 x float> %[[RES]]

// The same holds for an array of floats inside a struct.
typedef struct { float a[2]; } FloatArray;
void take_float_array(FloatArray s) { (void)s; }

// CIR: cir.func {{.*}}@take_float_array(%arg0: !cir.vector<2 x !cir.float>{{.*}})
// LLVM: define dso_local void @take_float_array(<2 x float> %{{[^,)]+}})

// A 16-bit float pair coerces to a vector of that same format.
typedef struct { _Float16 a, b; } TwoHalves;
void take_two_halves(TwoHalves s) { (void)s; }

// CIR: cir.func {{.*}}@take_two_halves(%arg0: !cir.vector<2 x !cir.f16>{{.*}})
// LLVM: define dso_local void @take_two_halves(<2 x half> %{{[^,)]+}})

typedef struct { __bf16 a, b; } TwoBFloats;
void take_two_bfloats(TwoBFloats s) { (void)s; }

// CIR: cir.func {{.*}}@take_two_bfloats(%arg0: !cir.vector<2 x !cir.bf16>{{.*}})
// LLVM: define dso_local void @take_two_bfloats(<2 x bfloat> %{{[^,)]+}})

// A 16-bit float sharing its eightbyte with a wider float widens the vector to
// the eightbyte rather than to the members.  The element format is always
// IEEE half here, so a bfloat pairing this way comes back as half too.
typedef struct { _Float16 h; float f; } HalfThenFloat;
void take_half_then_float(HalfThenFloat s) { (void)s; }

// CIR: cir.func {{.*}}@take_half_then_float(%arg0: !cir.vector<4 x !cir.f16>{{.*}})
// LLVM: define dso_local void @take_half_then_float(<4 x half> %{{[^,)]+}})

typedef struct { __bf16 b; float f; } BFloatThenFloat;
void take_bfloat_then_float(BFloatThenFloat s) { (void)s; }

// CIR: cir.func {{.*}}@take_bfloat_then_float(%arg0: !cir.vector<4 x !cir.f16>{{.*}})
// LLVM: define dso_local void @take_bfloat_then_float(<4 x half> %{{[^,)]+}})

// An IEEE quad reaches a register, where an x87 long double of the same width
// would go to memory.
typedef struct { __float128 q; } WrapQuad;
void take_wrap_quad(WrapQuad s) { (void)s; }

// CIR: cir.func {{.*}}@take_wrap_quad(%arg0: !cir.f128{{.*}})
// LLVM: define dso_local void @take_wrap_quad(fp128 %{{[^,)]+}})

// Three floats span two eightbytes: a vector for the first pair, a scalar for
// the remainder.
typedef struct { float x, y, z; } ThreeFloats;
void take_three_floats(ThreeFloats s) { (void)s; }

// CIR: cir.func {{.*}}@take_three_floats(%arg0: !cir.vector<2 x !cir.float>{{.*}}, %arg1: !cir.float{{.*}})
// LLVM: define dso_local void @take_three_floats(<2 x float> %{{[^,)]+}}, float %{{[^,)]+}})

// Four floats fill both eightbytes, so the coercion is the one record whose
// every field is a vector, in argument and in return position.
typedef struct { float a, b, c, d; } FourFloats;
FourFloats four_floats(FourFloats s) { return s; }

// CIR: cir.func {{.*}}@four_floats(%arg0: !cir.vector<2 x !cir.float>{{.*}}, %arg1: !cir.vector<2 x !cir.float>{{.*}}) -> ![[F32X2PAIR]]
// LLVM: define dso_local { <2 x float>, <2 x float> } @four_floats(<2 x float> %{{[^,)]+}}, <2 x float> %{{[^,)]+}})

void call_complex_float(_Complex float c) { complex_float(c); }

// CIR: cir.func {{.*}}@call_complex_float(%arg0: !cir.vector<2 x !cir.float>
// CIR:   cir.call @complex_float(%{{.+}}) : (!cir.vector<2 x !cir.float> {llvm.noundef}) -> !cir.vector<2 x !cir.float>
// LLVM: define dso_local void @call_complex_float(<2 x float> noundef %{{.+}})
// LLVM:   call <2 x float> @complex_float(<2 x float> noundef %{{.+}})
