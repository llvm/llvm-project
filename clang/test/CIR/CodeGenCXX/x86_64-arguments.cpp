// RUN: %clang_cc1 -no-enable-noundef-analysis -triple x86_64-unknown-unknown -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -no-enable-noundef-analysis -triple x86_64-unknown-unknown -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -no-enable-noundef-analysis -triple x86_64-unknown-unknown -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=LLVM,OGCG --input-file=%t.ll %s

// All cases from CodeGenCXX/x86_64-arguments.cpp (Itanium x86_64 only).
// Tests C++ struct passing with inheritance, member pointers, empty bases,
// packed structs, non-trivially-destructible types, and unions.

// Basic base class test.
struct f0_s0 { unsigned a; };
struct f0_s1 : public f0_s0 { void *b; };
void f0(f0_s1 a0) { }

// CIR-LABEL: cir.func {{.*}} @_Z2f05f0_s1
// LLVM-LABEL: define {{.*}} void @_Z2f05f0_s1(i32 %{{.*}}, ptr %{{.*}})

// Two eight-bytes in base class.
struct f1_s0 { unsigned a; unsigned b; float c; };
struct f1_s1 : public f1_s0 { float d;};
void f1(f1_s1 a0) { }

// CIR-LABEL: cir.func {{.*}} @_Z2f15f1_s1
// LLVM-LABEL: define {{.*}} void @_Z2f15f1_s1(i64 %{{.*}}, <2 x float> %{{.*}})

// Two eight-bytes in base class and merge.
struct f2_s0 { unsigned a; unsigned b; float c; };
struct f2_s1 : public f2_s0 { char d;};
void f2(f2_s1 a0) { }

// CIR-LABEL: cir.func {{.*}} @_Z2f25f2_s1
// LLVM-LABEL: define {{.*}} void @_Z2f25f2_s1(i64 %{{.*}}, i64 %{{.*}})

// PR5831
struct s3_0 {};
struct s3_1 { struct s3_0 a; long b; };
void f3(struct s3_1 x) {}

// The empty member owns eightbyte 0, so the live long is the second eightbyte
// and the coercion starts at byte 8.
// CIR-LABEL: cir.func {{.*}} @_Z2f34s3_1(%arg0: !s64i
// CIR:         %[[SLOT:.+]] = cir.alloca "coerce"
// CIR:         %[[U8:.+]] = cir.cast bitcast %[[SLOT]] : !cir.ptr<!rec_s3_1> -> !cir.ptr<!u8i>
// CIR:         %[[OFF:.+]] = cir.const #cir.int<8> : !s64i
// CIR:         %[[GEP:.+]] = cir.ptr_stride inbounds %[[U8]], %[[OFF]]
// CIR:         %[[HI:.+]] = cir.cast bitcast %[[GEP]] : !cir.ptr<!u8i> -> !cir.ptr<!s64i>
// CIR:         cir.store %arg0, %[[HI]] : !s64i, !cir.ptr<!s64i>
// LLVM-LABEL: define {{.*}} void @_Z2f34s3_1(
// LLVM-SAME:    i64 %[[ARG:[^,)]+]])
// LLVM:         %[[SLOT:.+]] = alloca %struct.s3_1, align 8
// LLVM:         %[[HI:.+]] = getelementptr inbounds i8, ptr %[[SLOT]], i64 8
// LLVM:         store i64 %[[ARG]], ptr %[[HI]], align 8

// Member data pointer and member function pointer.
struct s4 {};
typedef int s4::* s4_mdp;
typedef int (s4::*s4_mfp)();
s4_mdp f4_0(s4_mdp a) { return a; }
s4_mfp f4_1(s4_mfp a) { return a; }

// CIR-LABEL: cir.func {{.*}} @_Z4f4_0M2s4i
// CIR-LABEL: cir.func {{.*}} @_Z4f4_1M2s4FivE


// LLVM-LABEL: define {{.*}} i64 @_Z4f4_0M2s4i(i64 %{{.*}})
// LLVM: define {{.*}} @_Z4f4_1M2s4FivE(i64 %{{.*}}, i64 %{{.*}})

// Struct with member data pointer (fits in registers).
struct struct_with_mdp { char *a; s4_mdp b; };
void f_struct_with_mdp(struct_with_mdp a) { (void)a; }

// CIR-LABEL: cir.func {{.*}} @_Z17f_struct_with_mdp
// LLVM-LABEL: define {{.*}} void @{{.*}}f_struct_with_mdp{{.*}}(ptr %{{.*}}, i64 %{{.*}})

// Struct with member function pointer (too big, goes to memory).
struct struct_with_mfp_0 { char a; s4_mfp b; };
void f_struct_with_mfp_0(struct_with_mfp_0 a) { (void)a; }

// CIR-LABEL: cir.func {{.*}} @_Z19f_struct_with_mfp_0
// LLVM-LABEL: define {{.*}} void @{{.*}}f_struct_with_mfp_0{{.*}}(ptr byval(%struct{{.*}}) align 8 %{{.*}})

struct struct_with_mfp_1 { void *a; s4_mfp b; };
void f_struct_with_mfp_1(struct_with_mfp_1 a) { (void)a; }

// CIR-LABEL: cir.func {{.*}} @_Z19f_struct_with_mfp_1
// LLVM-LABEL: define {{.*}} void @{{.*}}f_struct_with_mfp_1{{.*}}(ptr byval(%struct{{.*}}) align 8 %{{.*}})

namespace PR7523 {
struct StringRef { char *a; };
void AddKeyword(StringRef, int x);
void foo() {
  AddKeyword(StringRef(), 4);
}
}

// CIR-LABEL: cir.func {{.*}} @_ZN6PR75233fooEv
// CIR:   cir.call @_ZN6PR752310AddKeywordENS_9StringRefEi


// LLVM-LABEL: define {{.*}} void @_ZN6PR75233fooEv(
// LLVM:   call void @_ZN6PR752310AddKeywordENS_9StringRefEi(ptr {{.*}}, i32 4)

namespace PR7742 {
  struct s2 { float a[2]; };
  struct c2 : public s2 {};
  c2 foo(c2 *P) { return c2(); }
}

// CIR-LABEL: cir.func {{.*}} @_ZN6PR77423fooEPNS_2c2E
// LLVM-LABEL: define {{.*}} <2 x float> @_ZN6PR77423fooEPNS_2c2E(ptr %{{.*}})

namespace PR5179 {
  struct B {};
  struct B1 : B { int* pa; };
  struct B2 : B { B1 b1; };
  const void *bar(B2 b2) { return b2.b1.pa; }
}

// The empty base owns eightbyte 0, so the pointer is read from byte 8.
// CIR-LABEL: cir.func {{.*}} @_ZN6PR51793barENS_2B2E(%arg0: !cir.ptr<!void>
// CIR:         %[[SLOT:.+]] = cir.alloca "coerce"
// CIR:         %[[U8:.+]] = cir.cast bitcast %[[SLOT]] : !cir.ptr<!rec_PR51793A3AB2> -> !cir.ptr<!u8i>
// CIR:         %[[OFF:.+]] = cir.const #cir.int<8> : !s64i
// CIR:         %[[GEP:.+]] = cir.ptr_stride inbounds %[[U8]], %[[OFF]]
// CIR:         %[[PA:.+]] = cir.cast bitcast %[[GEP]] : !cir.ptr<!u8i> -> !cir.ptr<!cir.ptr<!void>>
// CIR:         cir.store %arg0, %[[PA]] : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
// LLVM-LABEL: define {{.*}} ptr @_ZN6PR51793barENS_2B2E(
// LLVM-SAME:    ptr %[[ARG:[^,)]+]])
// LLVM:         %[[SLOT:.+]] = alloca %"struct.PR5179::B2", align 8
// LLVM:         %[[PA:.+]] = getelementptr inbounds i8, ptr %[[SLOT]], i64 8
// LLVM:         store ptr %[[ARG]], ptr %[[PA]], align 8

namespace test5 {
  struct Xbase { };
  struct Empty { };
  struct Y;
  struct X : public Xbase { Empty empty; Y f(); };
  struct Y : public X { Empty empty; };
  X getX();
  int takeY(const Y&, int y);
  void g() { takeY(getX().f(), 42); }
}

// CIR-LABEL: cir.func {{.*}} @_ZN5test51gEv
// CIR:   cir.alloca {{.*}} : !cir.ptr<!rec_{{.*}}Y>
// CIR:   cir.alloca {{.*}} : !cir.ptr<!rec_{{.*}}X>
// CIR:   cir.call @_ZN5test54getXEv
// CIR:   cir.call @_ZN5test51X1fEv
// CIR:   cir.call @_ZN5test55takeYERKNS_1YEi


// LLVM-LABEL: define {{.*}} void @_ZN5test51gEv()
// LLVM:   alloca %"struct.test5::Y"
// LLVM:   alloca %"struct.test5::X"
// OGCG:   alloca %"struct.test5::Y"

namespace test6 {
  struct outer { int x; struct epsilon_matcher {} e; int f; };
  int test(outer x) { return x.x + x.f; }
}

// CIR-LABEL: cir.func {{.*}} @_ZN5test64testENS_5outerE
// LLVM-LABEL: define {{.*}} i32 @_ZN5test64testENS_5outerE(i64 %{{.*}}, i32 %{{.*}})

namespace test7 {
  struct StringRef {char* ptr; long len; };
  class A { public: ~A(); };
  A x(A, A, long, long, StringRef) { return A(); }
  A y(A, long double, long, long, StringRef) { return A(); }
  struct StringDouble {char * ptr; double d;};
  A z(A, A, A, A, A, StringDouble) { return A(); }
  A zz(A, A, A, A, StringDouble) { return A(); }
}

// CIR-LABEL: cir.func {{.*}} @_ZN5test71xENS_1AES0_llNS_9StringRefE
// CIR-LABEL: cir.func {{.*}} @_ZN5test71yENS_1AEellNS_9StringRefE
// CIR-LABEL: cir.func {{.*}} @_ZN5test71zENS_1AES0_S0_S0_S0_NS_12StringDoubleE
// CIR-LABEL: cir.func {{.*}} @_ZN5test72zzENS_1AES0_S0_S0_NS_12StringDoubleE


// LLVM: define{{.*}} void @_ZN5test71xENS_1AES0_llNS_9StringRefE({{.*}} byval({{.*}}) align 8 {{%.*}})
// LLVM: define{{.*}} void @_ZN5test71yENS_1AEellNS_9StringRefE({{.*}} ptr
// LLVM: define{{.*}} void @_ZN5test71zENS_1AES0_S0_S0_S0_NS_12StringDoubleE({{.*}} byval({{.*}}) align 8 {{%.*}})
// LLVM: define{{.*}} void @_ZN5test72zzENS_1AES0_S0_S0_NS_12StringDoubleE({{.*}} ptr

namespace test8 {
  class A { char big[17]; };
  class B : public A {};
  void foo(B b);
  void bar() { B b; foo(b); }
}

// CIR-LABEL: cir.func {{.*}} @_ZN5test83barEv
// CIR:   cir.call @_ZN5test83fooENS_1BE


// LLVM-LABEL: define {{.*}} void @_ZN5test83barEv(
// LLVM:   call void @_ZN5test83fooENS_1BE(ptr byval(%"class.test8::B") align 8

namespace test9 {
  struct S { void *data[3]; };
  struct T { void *data[2]; };
  void foo(S*, T*) {}
  S a(int, int, int, int, T, void*) { return S(); }
  S* b(S* sret, int, int, int, int, T, void*) { return sret; }
  S c(int, int, int, T, void*) { return S(); }
  S* d(S* sret, int, int, int, T, void*) { return sret; }
}

// CIR-LABEL: cir.func {{.*}} @_ZN5test93fooEPNS_1SEPNS_1TE
// CIR-LABEL: cir.func {{.*}} @_ZN5test91aEiiiiNS_1TEPv
// CIR-LABEL: cir.func {{.*}} @_ZN5test91bEPNS_1SEiiiiNS_1TEPv
// CIR-LABEL: cir.func {{.*}} @_ZN5test91cEiiiNS_1TEPv
// CIR-LABEL: cir.func {{.*}} @_ZN5test91dEPNS_1SEiiiNS_1TEPv


// LLVM: define{{.*}} void @_ZN5test93fooEPNS_1SEPNS_1TE(ptr %{{.*}}, ptr %{{.*}})
// LLVM: define{{.*}} void @_ZN5test91aEiiiiNS_1TEPv(ptr dead_on_unwind noalias writable sret({{.*}}) align 8 {{%.*}}, i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}}, ptr byval({{.*}}) align 8 %{{.*}}, ptr %{{.*}})
// LLVM: define{{.*}} ptr @_ZN5test91bEPNS_1SEiiiiNS_1TEPv(ptr {{%.*}}, i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}}, ptr byval({{.*}}) align 8 %{{.*}}, ptr %{{.*}})
// LLVM: define{{.*}} void @_ZN5test91cEiiiNS_1TEPv(ptr dead_on_unwind noalias writable sret({{.*}}) align 8 {{%.*}}, i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}}, ptr {{%.*}}, ptr {{%.*}}, ptr %{{.*}})
// LLVM: define{{.*}} ptr @_ZN5test91dEPNS_1SEiiiNS_1TEPv(ptr {{%.*}}, i32 %{{.*}}, i32 %{{.*}}, i32 %{{.*}}, ptr {{%.*}}, ptr {{%.*}}, ptr %{{.*}})

namespace test10 {
#pragma pack(1)
struct BasePacked { char one; short two; };
#pragma pack()
struct DerivedPacked : public BasePacked { int three; };
int FuncForDerivedPacked(DerivedPacked d) { return d.three; }
}

// CIR-LABEL: cir.func {{.*}} @_ZN6test1020FuncForDerivedPackedENS_13DerivedPackedE
// LLVM-LABEL: define {{.*}} i32 @_ZN6test1020FuncForDerivedPackedENS_13DerivedPackedE(ptr byval({{.*}}) align 8

namespace test11 {
union U {
  float f1;
  char __attribute__((__vector_size__(1))) f2;
};
int f(union U u) { return u.f2[1]; }
}

// CIR-LABEL: cir.func {{.*}} @_ZN6test111fENS_1UE
// LLVM-LABEL: define {{.*}} i32 @_ZN6test111fENS_1UE(i32
