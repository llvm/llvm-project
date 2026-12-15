// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t.cir 2> %t-before.cir
// RUN: FileCheck --input-file=%t-before.cir %s --check-prefix=CIR-BEFORE
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -fclangir -emit-cir -mmlir -mlir-print-ir-before=cir-cxxabi-lowering %s -o %t-arm64.cir 2> %t-arm64-before.cir
// RUN: FileCheck --input-file=%t-arm64-before.cir %s --check-prefix=CIR-BEFORE
// RUN: FileCheck --input-file=%t-arm64.cir %s --check-prefix=CIR
//
// The generic ARM (ARM32) and Apple ARM64 C++ ABIs. The CIR and classic codegen
// outputs share all the LLVM checks. The iOS and WatchOS kinds map to the same
// code as generic ARM and are covered by other tests.
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -fclangir -emit-llvm %s -o %t-arm-cir.ll
// RUN: FileCheck --input-file=%t-arm-cir.ll %s --check-prefixes=LLVM,ARM,ARM32
// RUN: %clang_cc1 -std=c++17 -triple armv7-unknown-linux-gnueabi -emit-llvm %s -o %t-arm.ll
// RUN: FileCheck --input-file=%t-arm.ll %s --check-prefixes=LLVM,ARM,ARM32
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -fclangir -emit-llvm %s -o %t-arm64-cir.ll
// RUN: FileCheck --input-file=%t-arm64-cir.ll %s --check-prefixes=LLVM,ARM,ARM64
// RUN: %clang_cc1 -std=c++17 -triple arm64-apple-ios -emit-llvm %s -o %t-arm64.ll
// RUN: FileCheck --input-file=%t-arm64.ll %s --check-prefixes=LLVM,ARM,ARM64
//
// Generic AArch64 is plain Itanium (classic uses ItaniumCXXABI for it, not
// ARMCXXABI), so none of the ARM ABI behavior below applies to it.
// RUN: %clang_cc1 -std=c++17 -triple aarch64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-aarch64-cir.ll
// RUN: FileCheck --input-file=%t-aarch64-cir.ll %s --check-prefixes=LLVM,AARCH64
// RUN: %clang_cc1 -std=c++17 -triple aarch64-unknown-linux-gnu -emit-llvm %s -o %t-aarch64.ll
// RUN: FileCheck --input-file=%t-aarch64.ll %s --check-prefixes=LLVM,AARCH64

struct S {
  S();
  ~S();
  int x;
};
struct alignas(16) A {
  ~A();
};
struct Plain {
  static void operator delete[](void *, __SIZE_TYPE__);
  int x;
};
struct Trivial {
  int x;
};
struct E {
  ~E();
};

S *new_s(int n) { return new S[n]; }
void delete_s(S *p) { delete[] p; }
A *new_a(int n) { return new A[n]; }
void delete_a(A *p) { delete[] p; }
void delete_plain(Plain *p) { delete[] p; }
Trivial *new_trivial(int n) { return new Trivial[n]; }
void delete_trivial(Trivial *p) { delete[] p; }
E *new_e(int n) { return new E[n]; }
S (*new_s2(int n))[3] { return new S[n][3]; }

// In the ARM ABI the array cookie is always two size_t's at the start of the
// allocation, the element size and then the element count, padded to the
// element's alignment. In the Itanium ABI it is only the (right-justified)
// element count.

// LLVM-LABEL: define {{.*}}ptr @_Z5new_si(
// LLVM:         %[[S_ALLOC:.*]] = call {{.*}}ptr @_Zna{{[jm]}}(
// ARM32:        store i32 4, ptr %[[S_ALLOC]], align 4
// ARM32-NEXT:   %[[S_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[S_ALLOC]], i32 4
// ARM32-NEXT:   store i32 %{{.*}}, ptr %[[S_COUNT_PTR]], align 4
// ARM32-NEXT:   %[[S_DATA:.*]] = getelementptr inbounds i8, ptr %[[S_ALLOC]], i32 8
// ARM64:        store i64 4, ptr %[[S_ALLOC]], align 8
// ARM64-NEXT:   %[[S_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[S_ALLOC]], i64 8
// ARM64-NEXT:   store i64 %{{.*}}, ptr %[[S_COUNT_PTR]], align 8
// ARM64-NEXT:   %[[S_DATA:.*]] = getelementptr inbounds i8, ptr %[[S_ALLOC]], i64 16
// AARCH64:      store i64 %{{.*}}, ptr %[[S_ALLOC]], align 8
// AARCH64-NEXT: %[[S_DATA:.*]] = getelementptr inbounds i8, ptr %[[S_ALLOC]], i64 8
// ARM:          call {{.*}}ptr @_ZN1SC1Ev(
// AARCH64:      call void @_ZN1SC1Ev(
// LLVM:         ret ptr %[[S_DATA]]

// LLVM-LABEL: define {{.*}}void @_Z8delete_sP1S(
// ARM32:        %[[DS_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i32 -8
// ARM32-NEXT:   %[[DS_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[DS_ALLOC]], i32 4
// ARM32-NEXT:   %[[DS_COUNT:.*]] = load i32, ptr %[[DS_COUNT_PTR]], align 4
// ARM64:        %[[DS_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 -16
// ARM64-NEXT:   %[[DS_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[DS_ALLOC]], i64 8
// ARM64-NEXT:   %[[DS_COUNT:.*]] = load i64, ptr %[[DS_COUNT_PTR]], align 4
// AARCH64:      %[[DS_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 -8
// AARCH64-NEXT: %[[DS_COUNT:.*]] = load i64, ptr %[[DS_ALLOC]], align 4
// ARM:          call {{.*}}ptr @_ZN1SD1Ev(
// AARCH64:      call void @_ZN1SD1Ev(
// ARM32:        %[[DS_BYTES:.*]] = mul i32 4, %[[DS_COUNT]]
// ARM32-NEXT:   %[[DS_SIZE:.*]] = add i32 %[[DS_BYTES]], 8
// ARM32:        call void @_ZdaPv{{[jm]}}(ptr {{.*}}%[[DS_ALLOC]], i32 {{.*}}%[[DS_SIZE]])
// ARM64:        %[[DS_BYTES:.*]] = mul i64 4, %[[DS_COUNT]]
// ARM64-NEXT:   %[[DS_SIZE:.*]] = add i64 %[[DS_BYTES]], 16
// ARM64:        call void @_ZdaPvm(ptr {{.*}}%[[DS_ALLOC]], i64 {{.*}}%[[DS_SIZE]])
// AARCH64:      %[[DS_BYTES:.*]] = mul i64 4, %[[DS_COUNT]]
// AARCH64-NEXT: %[[DS_SIZE:.*]] = add i64 %[[DS_BYTES]], 8
// AARCH64:      call void @_ZdaPvm(ptr {{.*}}%[[DS_ALLOC]], i64 {{.*}}%[[DS_SIZE]])

// An overaligned element pads the whole cookie out to the element alignment:
// both ARM words sit at the start of the padding, rather than the Itanium
// count being right-justified in it.

// LLVM-LABEL: define {{.*}}ptr @_Z5new_ai(
// LLVM:         %[[A_ALLOC:.*]] = call {{.*}}ptr @_Zna{{[jm](St11align_val_t)?}}(
// ARM32:        store i32 16, ptr %[[A_ALLOC]], align 16
// ARM32-NEXT:   %[[A_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[A_ALLOC]], i32 4
// ARM32-NEXT:   store i32 %{{.*}}, ptr %[[A_COUNT_PTR]], align 4
// ARM32-NEXT:   %[[A_DATA:.*]] = getelementptr inbounds i8, ptr %[[A_ALLOC]], i32 16
// ARM64:        store i64 16, ptr %[[A_ALLOC]], align 16
// ARM64-NEXT:   %[[A_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[A_ALLOC]], i64 8
// ARM64-NEXT:   store i64 %{{.*}}, ptr %[[A_COUNT_PTR]], align 8
// ARM64-NEXT:   %[[A_DATA:.*]] = getelementptr inbounds i8, ptr %[[A_ALLOC]], i64 16
// AARCH64:      %[[A_COOKIE:.*]] = getelementptr inbounds i8, ptr %[[A_ALLOC]], i64 8
// AARCH64-NEXT: store i64 %{{.*}}, ptr %[[A_COOKIE]], align 8
// AARCH64-NEXT: %[[A_DATA:.*]] = getelementptr inbounds i8, ptr %[[A_ALLOC]], i64 16
// LLVM:         ret ptr %[[A_DATA]]

// LLVM-LABEL: define {{.*}}void @_Z8delete_aP1A(
// ARM32:        %[[DA_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i32 -16
// ARM32-NEXT:   %[[DA_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[DA_ALLOC]], i32 4
// ARM32-NEXT:   load i32, ptr %[[DA_COUNT_PTR]], align 4
// ARM64:        %[[DA_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 -16
// ARM64-NEXT:   %[[DA_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[DA_ALLOC]], i64 8
// ARM64-NEXT:   load i64, ptr %[[DA_COUNT_PTR]], align 8
// AARCH64:      %[[DA_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 -16
// AARCH64-NEXT: %[[DA_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[DA_ALLOC]], i64 8
// AARCH64-NEXT: load i64, ptr %[[DA_COUNT_PTR]], align 8

// A type with no destructor still needs a cookie when its operator delete[]
// takes the size of the allocation.

// LLVM-LABEL: define {{.*}}void @_Z12delete_plainP5Plain(
// ARM32:        %[[DP_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i32 -8
// ARM32-NEXT:   %[[DP_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[DP_ALLOC]], i32 4
// ARM32-NEXT:   %[[DP_COUNT:.*]] = load i32, ptr %[[DP_COUNT_PTR]], align 4
// ARM32:        %[[DP_BYTES:.*]] = mul i32 4, %[[DP_COUNT]]
// ARM32-NEXT:   %[[DP_SIZE:.*]] = add i32 %[[DP_BYTES]], 8
// ARM32:        call void @_ZN5PlaindaEPv{{[jm]}}(ptr {{.*}}%[[DP_ALLOC]], i32 {{.*}}%[[DP_SIZE]])
// ARM64:        %[[DP_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 -16
// ARM64-NEXT:   %[[DP_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[DP_ALLOC]], i64 8
// ARM64-NEXT:   %[[DP_COUNT:.*]] = load i64, ptr %[[DP_COUNT_PTR]], align 4
// ARM64:        %[[DP_BYTES:.*]] = mul i64 4, %[[DP_COUNT]]
// ARM64-NEXT:   %[[DP_SIZE:.*]] = add i64 %[[DP_BYTES]], 16
// ARM64:        call void @_ZN5PlaindaEPvm(ptr {{.*}}%[[DP_ALLOC]], i64 {{.*}}%[[DP_SIZE]])
// AARCH64:      %[[DP_ALLOC:.*]] = getelementptr inbounds i8, ptr %{{.*}}, i64 -8
// AARCH64-NEXT: %[[DP_COUNT:.*]] = load i64, ptr %[[DP_ALLOC]], align 4
// AARCH64:      %[[DP_BYTES:.*]] = mul i64 4, %[[DP_COUNT]]
// AARCH64-NEXT: %[[DP_SIZE:.*]] = add i64 %[[DP_BYTES]], 8
// AARCH64:      call void @_ZN5PlaindaEPvm(ptr {{.*}}%[[DP_ALLOC]], i64 {{.*}}%[[DP_SIZE]])

// No cookie when the element needs neither a destructor nor a sized delete.

// LLVM-LABEL: define {{.*}}ptr @_Z11new_triviali(
// LLVM-NOT:     getelementptr
// LLVM:         ret ptr
// LLVM-LABEL: define {{.*}}void @_Z14delete_trivialP7Trivial(
// LLVM-NOT:     getelementptr
// LLVM:         call void @_ZdaPv(

// The ARM cookie always has the size of the element type, even if that is
// empty. For a multidimensional array that is the size of the innermost
// element, and the count is the number of all the elements.

// LLVM-LABEL: define {{.*}}ptr @_Z5new_ei(
// LLVM:         %[[E_ALLOC:.*]] = call {{.*}}ptr @_Zna{{[jm]}}(
// ARM32:        store i32 1, ptr %[[E_ALLOC]], align 4
// ARM32-NEXT:   %[[E_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[E_ALLOC]], i32 4
// ARM32-NEXT:   store i32 %{{.*}}, ptr %[[E_COUNT_PTR]], align 4
// ARM64:        store i64 1, ptr %[[E_ALLOC]], align 8
// ARM64-NEXT:   %[[E_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[E_ALLOC]], i64 8
// ARM64-NEXT:   store i64 %{{.*}}, ptr %[[E_COUNT_PTR]], align 8
// AARCH64:      store i64 %{{.*}}, ptr %[[E_ALLOC]], align 8

// LLVM-LABEL: define {{.*}}ptr @_Z6new_s2i(
// ARM32:        %[[S2_COUNT:.*]] = mul i32 %{{.*}}, 3
// ARM64:        %[[S2_COUNT:.*]] = mul i64 %{{.*}}, 3
// AARCH64:      %[[S2_COUNT:.*]] = mul i64 %{{.*}}, 3
// LLVM:         %[[S2_ALLOC:.*]] = call {{.*}}ptr @_Zna{{[jm]}}(
// ARM32:        store i32 4, ptr %[[S2_ALLOC]], align 4
// ARM32-NEXT:   %[[S2_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[S2_ALLOC]], i32 4
// ARM32-NEXT:   store i32 %[[S2_COUNT]], ptr %[[S2_COUNT_PTR]], align 4
// ARM64:        store i64 4, ptr %[[S2_ALLOC]], align 8
// ARM64-NEXT:   %[[S2_COUNT_PTR:.*]] = getelementptr inbounds i8, ptr %[[S2_ALLOC]], i64 8
// ARM64-NEXT:   store i64 %[[S2_COUNT]], ptr %[[S2_COUNT_PTR]], align 8
// AARCH64:      store i64 %[[S2_COUNT]], ptr %[[S2_ALLOC]], align 8

// The layout of the cookie of a new[] is not expanded before the C++ ABI is
// lowered: its initialization is an operation that does not say anything about
// the ABI, only about the element type.

// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z5new_si(
// Note: Arm32 and 64 bit share these checks, so the wildcard for 32 vs 64 bit
// size_t, as well as the optional alignment is to handle those diffs.
// CIR-BEFORE:         cir.array_cookie.init %{{.*}}, %{{.*}} alignment({{[0-9]+}}) element_align(4) : !cir.ptr<!void>, !u{{32|64}}i -> !cir.ptr<!rec_S>
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z8delete_sP1S(
// CIR-BEFORE:         cir.delete_array %{{.*}} : !cir.ptr<!rec_S> delete_fn(@_ZdaPv{{[jm]}}) delete_params<size = true> element_dtor(@_ZN1SD1Ev) element_align(4)
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z5new_ai(
// CIR-BEFORE:         cir.array_cookie.init %{{.*}}, %{{.*}} alignment({{[0-9]+}}) element_align(16) : !cir.ptr<!void>, !u{{32|64}}i -> !cir.ptr<!rec_A>
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z8delete_aP1A(
// CIR-BEFORE:         cir.delete_array %{{.*}} : !cir.ptr<!rec_A> delete_fn(@_ZdaPv{{[jm](St11align_val_t)?}}) delete_params<size = true{{(, alignment = 16)?}}> element_dtor(@_ZN1AD1Ev) element_align(16)
// CIR-BEFORE-LABEL: cir.func {{.*}}@_Z6new_s2i(
// CIR-BEFORE:         cir.array_cookie.init %{{.*}}, %{{.*}} alignment({{[0-9]+}}) element_align(4) : !cir.ptr<!void>, !u{{32|64}}i -> !cir.ptr<!rec_S>

// Constructors and destructors return `this` in the ARM ABI.

struct T {
  T();
  ~T();
};
T::T() {}
T::~T() {}

// CIR-LABEL: cir.func {{.*}}@_ZN1TC2Ev(%{{.*}}: !cir.ptr<!rec_T> {{.*}}-> (!cir.ptr<!rec_T> {llvm.noundef})
// CIR:         cir.return implicit %{{.*}} : !cir.ptr<!rec_T>
// CIR-LABEL: cir.func {{.*}}@_ZN1TD2Ev(%{{.*}}: !cir.ptr<!rec_T> {{.*}}-> (!cir.ptr<!rec_T> {llvm.noundef})
// CIR:         cir.return implicit %{{.*}} : !cir.ptr<!rec_T>

// ARM-LABEL: define {{.*}}ptr @_ZN1TC2Ev(ptr {{.*}}%{{.*}})
// ARM:         ret ptr
// ARM-LABEL: define {{.*}}ptr @_ZN1TD2Ev(ptr {{.*}}%{{.*}})
// ARM:         ret ptr
// AARCH64-LABEL: define {{.*}}void @_ZN1TC2Ev(
// AARCH64:       ret void
// AARCH64-LABEL: define {{.*}}void @_ZN1TD2Ev(
// AARCH64:       ret void

// The result of a destructor thunk is indeterminate in the ARM ABI.

struct B1 {
  virtual void f();
  int a;
};
struct B2 {
  virtual ~B2();
  int b;
};
struct D : B1, B2 {
  ~D();
};
D::~D() {}

// CIR-LABEL: cir.func {{.*}}@_ZThn{{[0-9]+}}_N1DD1Ev(
// CIR:         %[[THUNK_CALL:.*]] = cir.call @_ZN1DD1Ev(%{{.*}}) tail nothrow
// CIR-NEXT:    %[[UNDEF:.*]] = cir.const #cir.undef : !cir.ptr<!rec_D>
// CIR-NEXT:    cir.store align({{4|8}}) %[[UNDEF]], %{{.*}}
// CIR-NEXT:    %[[THUNK_RET:.*]] = cir.load %{{.*}}
// CIR-NEXT:    cir.return %[[THUNK_RET]] : !cir.ptr<!rec_D>

// ARM-LABEL: define {{.*}}ptr @_ZThn{{[0-9]+}}_N1DD1Ev(
// ARM:         tail call {{.*}}ptr @_ZN1DD1Ev(
// ARM-NEXT:    ret ptr undef
// AARCH64-LABEL: define {{.*}}void @_ZThn16_N1DD1Ev(
// AARCH64:       tail call void @_ZN1DD1Ev(
// AARCH64-NEXT:  ret void
