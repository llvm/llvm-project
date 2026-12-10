// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s --implicit-check-not=sanitizer_metadata
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-arm-cir.ll
// RUN: FileCheck --input-file=%t-arm-cir.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t-arm.ll
// RUN: FileCheck --input-file=%t-arm.ll --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fvisibility=hidden -fclangir -emit-llvm %s -o %t-hidden-cir.ll
// RUN: FileCheck --input-file=%t-hidden-cir.ll --check-prefix=HIDDEN %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fvisibility=hidden -emit-llvm %s -o %t-hidden.ll
// RUN: FileCheck --input-file=%t-hidden.ll --check-prefix=HIDDEN %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -mconstructor-aliases -fclangir -emit-llvm %s -o %t-alias-cir.ll
// RUN: FileCheck --input-file=%t-alias-cir.ll --check-prefix=ALIAS %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -mconstructor-aliases -emit-llvm %s -o %t-alias.ll
// RUN: FileCheck --input-file=%t-alias.ll --check-prefix=ALIAS %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -O1 -disable-llvm-passes -fclangir -emit-llvm %s -o %t-avail-cir.ll
// RUN: FileCheck --input-file=%t-avail-cir.ll --check-prefix=AVAIL %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -O1 -disable-llvm-passes -emit-llvm %s -o %t-avail.ll
// RUN: FileCheck --input-file=%t-avail.ll --check-prefix=AVAIL %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -fclangir -emit-llvm %s -o %t-nortti-cir.ll
// RUN: FileCheck --input-file=%t-nortti-cir.ll --check-prefix=NORTTI %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fno-rtti -fexperimental-relative-c++-abi-vtables -emit-llvm %s -o %t-nortti.ll
// RUN: FileCheck --input-file=%t-nortti.ll --check-prefix=NORTTI %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fsanitize=hwaddress -fclangir -emit-cir %s -o %t-hwasan.cir
// RUN: FileCheck --input-file=%t-hwasan.cir --check-prefix=HWASAN %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fsanitize=hwaddress -fclangir -emit-cir %s -o %t-hwasan-std.cir
// RUN: FileCheck --input-file=%t-hwasan-std.cir --check-prefix=NOHWASAN %s
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -fexperimental-relative-c++-abi-vtables -fsanitize=address -fclangir -emit-cir %s -o %t-asan.cir
// RUN: FileCheck --input-file=%t-asan.cir --check-prefix=NOHWASAN %s


struct A {
  virtual void f();
  virtual void g() = 0;
  int a;
};

struct B {
  virtual void h();
  int b;
};

struct C : A, B {
  void f() override;
  void g() override;
  void h() override;
};

void A::f() {}
void B::h() {}
void C::f() {}
void C::g() {}
void C::h() {}

struct V {
  virtual ~V();
  int v;
};

struct D : virtual V {
  D();
};

D::D() {}

// With constructor aliases, the complete destructor is an alias of the base
// one.
struct F {
  virtual ~F();
  virtual void f();
};

F::~F() {}
void F::f() {}

// A class whose key function is defined elsewhere has its vtable emitted as
// available_externally when optimizing. That one is defined under its own name,
// since it is not emitted in this linkage unit, and so has no local name or
// alias.
struct K {
  virtual void f();
  K();
};

K::K() {}

namespace {
struct E {
  virtual void f();
};
void E::f() {}
} // namespace

void *makeE() { return new E; }

// A single inheritance class has a type_info of the runtime's
// __si_class_type_info. Defining the vtable of that class in this TU, as the
// runtime library does, makes the type_info point at its address point.
namespace __cxxabiv1 {
class __si_class_type_info {
public:
  virtual ~__si_class_type_info();
};
__si_class_type_info::~__si_class_type_info() {}
} // namespace __cxxabiv1

struct G : A {
  void f() override;
};
void G::f() {}

// X has a construction vtable for its base W, which has a virtual base.
struct W : virtual V {
  W();
};
struct X : W {
  X();
};
W::W() {}
X::X() {}

// CIR: @_ZTV1A = #cir.vtable<{#cir.const_array<[#cir.vtable_offset<0> : !cir.vtable_entry, #cir.global_view<@_ZTI1A> : !cir.vtable_entry, #cir.global_view<@_ZN1A1fEv> : !cir.vtable_entry, #cir.global_view<@__cxa_pure_virtual> : !cir.vtable_entry]> : !cir.array<!cir.vtable_entry x 4>}, address_points = [#cir.address_point<index = 0, offset = 2>]>

// The type_infos refer to the address point of the vtable of the runtime with
// an offset in bytes from its symbol, 2 entries of 4 bytes, which is declared
// as an array of pointers, whatever the layout of the vtables.
// CIR: @_ZTVN10__cxxabiv117__class_type_infoE : !cir.array<!cir.ptr<!u8i> x 0> loc(
// CIR: @_ZTI1A = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv117__class_type_infoE, 8, inbounds true> : !cir.ptr<!u8i>, #cir.global_view<@_ZTS1A> : !cir.ptr<!u8i>}>
// CIR: @_ZTI1G = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv120__si_class_type_infoE, 8, inbounds true> : !cir.ptr<!u8i>, #cir.global_view<@_ZTS1G> : !cir.ptr<!u8i>, #cir.global_view<@_ZTI1A> : !cir.ptr<!u8i>}>

// The vtables that can be preempted are defined under a local name, as the
// offsets in them have to be to a symbol that cannot be. Their own names are
// aliases to that. Classic codegen and CIR do not mark the offsets of the
// entries to the address point the same way (CIR adds `nuw`), so what follows
// that is not checked here. The offsets are checked where they are lowered.
// LLVM-DAG: @_ZTV1A.local = internal constant { [4 x i32] } { [4 x i32] [i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1A.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// LLVM-DAG: ptr dso_local_equivalent @_ZN1A1fEv to i64)
// LLVM-DAG: ptr dso_local_equivalent @__cxa_pure_virtual to i64)
// LLVM-DAG: @_ZTV1B.local = internal constant { [3 x i32] } { [3 x i32] [i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1B.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// LLVM-DAG: ptr dso_local_equivalent @_ZN1B1hEv to i64)
// LLVM-DAG: @_ZTV1C.local = internal constant { [5 x i32], [3 x i32] } { [5 x i32] [i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1C.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// LLVM-DAG: ptr dso_local_equivalent @_ZN1C1fEv to i64)
// LLVM-DAG: ptr dso_local_equivalent @_ZN1C1gEv to i64)
// LLVM-DAG: ptr dso_local_equivalent @_ZN1C1hEv to i64)
// LLVM-DAG: ptr dso_local_equivalent @_ZThn16_N1C1hEv to i64)
// LLVM-DAG: @_ZTV1D.local = linkonce_odr hidden constant { [5 x i32], [5 x i32] } { [5 x i32] [i32 8, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1D.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// LLVM-DAG: ptr dso_local_equivalent @_ZN1DD1Ev to i64)
// LLVM-DAG: ptr dso_local_equivalent @_ZN1DD0Ev to i64)
// LLVM-DAG: ptr dso_local_equivalent @_ZTv0_n12_N1DD1Ev to i64)
// LLVM-DAG: ptr dso_local_equivalent @_ZTv0_n12_N1DD0Ev to i64)
// LLVM-DAG: @_ZTVN12_GLOBAL__N_11EE = internal constant { [3 x i32] } { [3 x i32] [i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTIN12_GLOBAL__N_11EE.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// LLVM-DAG: ptr dso_local_equivalent @_ZN12_GLOBAL__N_11E1fEv to i64)
// LLVM-DAG: [3 x i32] [i32 -16, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1C.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// LLVM-DAG: [5 x i32] [i32 -8, i32 -8, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1D.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// LLVM-DAG: @_ZTV1A = alias { [4 x i32] }, ptr @_ZTV1A.local
// LLVM-DAG: @_ZTV1B = alias { [3 x i32] }, ptr @_ZTV1B.local
// LLVM-DAG: @_ZTV1C = alias { [5 x i32], [3 x i32] }, ptr @_ZTV1C.local
// LLVM-DAG: @_ZTV1D = linkonce_odr alias { [5 x i32], [5 x i32] }, ptr @_ZTV1D.local

// The type_info objects point at the address point of the runtime's vtable for
// their kind of class, which is 8 bytes (offset-to-top and RTTI) into it, and
// the vtables refer to them through the proxies. Both mark the offset inbounds,
// but CIR's is also `nuw`, which is inferred when translating to LLVM IR, and
// has a 64-bit index where classic codegen's is 32-bit.
// LLVM-DAG: @_ZTI1A = constant { ptr, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv117__class_type_infoE, i{{32|64}} 8), ptr @_ZTS1A }
// LLVM-DAG: @_ZTI1C = constant { ptr, ptr, i32, i32, ptr, i64, ptr, i64 } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv121__vmi_class_type_infoE, i{{32|64}} 8), ptr @_ZTS1C, i32 0, i32 2, ptr @_ZTI1A, i64 2, ptr @_ZTI1B, i64 4098 }
// LLVM-DAG: @_ZTI1A.rtti_proxy = linkonce_odr hidden unnamed_addr constant ptr @_ZTI1A, comdat
// LLVM-DAG: @_ZTI1D.rtti_proxy = linkonce_odr hidden unnamed_addr constant ptr @_ZTI1D, comdat

// The runtime's vtables that are only declared are arrays of pointers. CIR also
// gives them an alignment.
// LLVM-DAG: @_ZTVN10__cxxabiv117__class_type_infoE = external global [0 x ptr]{{$}}
// LLVM-DAG: @_ZTVN10__cxxabiv121__vmi_class_type_infoE = external global [0 x ptr]{{$}}

// When the runtime's vtable is defined in this TU, the type_info refers to its
// alias, like it does to the declaration of one that is not.
// LLVM-DAG: @_ZTVN10__cxxabiv120__si_class_type_infoE.local = internal constant { [4 x i32] }
// LLVM-DAG: @_ZTVN10__cxxabiv120__si_class_type_infoE = alias { [4 x i32] }, ptr @_ZTVN10__cxxabiv120__si_class_type_infoE.local
// LLVM-DAG: @_ZTI1G = constant { ptr, ptr, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv120__si_class_type_infoE, i{{32|64}} 8), ptr @_ZTS1G, ptr @_ZTI1A }

// A vtable that is defined elsewhere is declared with the entries of the
// layout too.
// CIR-DAG: @_ZTV1V : !rec_anon_struct
// LLVM-DAG: @_ZTV1V = external constant { [4 x i32] }, align 4

// A VTT refers to the vtable by the name it is defined under, as the
// constructors do.
// LLVM-DAG: @_ZTT1D = linkonce_odr unnamed_addr constant [2 x ptr] [ptr getelementptr inbounds
// LLVM-DAG: inrange(-12, 8) (i8, ptr @_ZTV1D.local, i64 12), ptr getelementptr inbounds
// LLVM-DAG: inrange(-12, 8) (i8, ptr @_ZTV1D.local, i64 32)], comdat, align 8

// The constructor stores the address points of the vtable that it is defined
// under: the one of D, and the one of its virtual base V. Classic codegen marks
// these with `inrange`, which CIR does not yet, with or without relative
// vtables, so the GEPs are checked after their flags.
// LLVM-LABEL: @_ZN1DC1Ev(
// LLVM: store ptr getelementptr inbounds
// LLVM-SAME: (i8, ptr @_ZTV1D.local, i64 12), ptr %
// LLVM: store ptr getelementptr inbounds
// LLVM-SAME: (i8, ptr @_ZTV1D.local, i64 32), ptr %

// With hidden visibility the vtables cannot be preempted to begin with, so they
// are not aliased.
// HIDDEN-NOT: .local
// HIDDEN-DAG: @_ZTV1A = hidden constant { [4 x i32] }
// HIDDEN-DAG: @_ZTV1B = hidden constant { [3 x i32] }
// HIDDEN-DAG: @_ZTV1C = hidden constant { [5 x i32], [3 x i32] }
// HIDDEN-DAG: @_ZTV1D = linkonce_odr hidden constant { [5 x i32], [5 x i32] }
// HIDDEN-DAG: @_ZTVN12_GLOBAL__N_11EE = internal constant { [3 x i32] }
// HIDDEN-NOT: .local

// The entry of an alias is the function that it is an alias of, like in classic
// codegen, and not the alias.
// ALIAS-DAG: @_ZTV1F.local = internal constant { [5 x i32] } { [5 x i32] [i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1F.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// ALIAS-DAG: ptr dso_local_equivalent @_ZN1FD2Ev to i64)
// ALIAS-DAG: ptr dso_local_equivalent @_ZN1FD0Ev to i64)
// ALIAS-DAG: ptr dso_local_equivalent @_ZN1F1fEv to i64)
// ALIAS-DAG: @_ZN1FD1Ev = unnamed_addr alias void (ptr), ptr @_ZN1FD2Ev

// AVAIL: @_ZTV1K = available_externally constant { [3 x i32] } { [3 x i32] [i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr @_ZTI1K.rtti_proxy to i64), i64 ptrtoint (ptr getelementptr inbounds
// AVAIL-SAME: ptr dso_local_equivalent @_ZN1K1fEv to i64)
// AVAIL-LABEL: @_ZN1KC2Ev(
// AVAIL: store ptr getelementptr inbounds
// AVAIL-SAME: (i8, ptr @_ZTV1K, i64 8), ptr %
// AVAIL-NOT: @_ZTV1K.local

// Without RTTI the slot for it in a vtable is a null entry, not an offset to a
// proxy, and there are no proxies. The flags of the offsets to the address
// point differ between CIR and classic codegen, so what follows them is not
// checked, as above.
// NORTTI-DAG: @_ZTV1A.local = internal unnamed_addr constant { [4 x i32] } { [4 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1A1fEv to i64), i64 ptrtoint (ptr getelementptr inbounds
// NORTTI-DAG: @_ZTV1B.local = internal unnamed_addr constant { [3 x i32] } { [3 x i32] [i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1B1hEv to i64), i64 ptrtoint (ptr getelementptr inbounds
// NORTTI-DAG: @_ZTV1D.local = linkonce_odr hidden unnamed_addr constant { [5 x i32], [5 x i32] } { [5 x i32] [i32 8, i32 0, i32 0, i32 trunc (i64 sub (i64 ptrtoint (ptr dso_local_equivalent @_ZN1DD1Ev to i64), i64 ptrtoint (ptr getelementptr inbounds
// NORTTI-DAG: @_ZTV1A = unnamed_addr alias { [4 x i32] }, ptr @_ZTV1A.local
// NORTTI-DAG: @_ZTV1B = unnamed_addr alias { [3 x i32] }, ptr @_ZTV1B.local
// NORTTI-DAG: @_ZTV1D = linkonce_odr unnamed_addr alias { [5 x i32], [5 x i32] }, ptr @_ZTV1D.local

// With hwasan the vtables are not instrumented, as the tag in the pointer to
// one could fail the overflow check of the 32-bit offsets in it. That includes
// the vtables with a local name, the ones that are not external, and the
// construction vtables.
// HWASAN-DAG: @_ZTV1A = {{.*}} sanitizer_metadata<no_hw_address = true>
// HWASAN-DAG: @_ZTV1D = {{.*}} sanitizer_metadata<no_hw_address = true>
// HWASAN-DAG: @_ZTVN12_GLOBAL__N_11EE = {{.*}} sanitizer_metadata<no_hw_address = true>
// HWASAN-DAG: @_ZTC1X0_1W = {{.*}} sanitizer_metadata<no_hw_address = true>
// The type_info is not one of them.
// HWASAN-NOT: @_ZTI1A = {{.*}} sanitizer_metadata

// Without hwasan, or when the vtables are not relative, nothing is excluded
// from the sanitizers.
// NOHWASAN-NOT: sanitizer_metadata
