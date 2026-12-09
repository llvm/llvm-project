// RUN: %clang_cc1 -std=c++11 -triple arm64-apple-darwin -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefixes=CIR
// RUN: %clang_cc1 -std=c++11 -triple arm64-apple-darwin -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefixes=LLVM,LLVMCIR
// RUN: %clang_cc1 -std=c++11 -triple arm64-apple-darwin -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefixes=LLVM,OGCG
// RUN: %clang_cc1 -std=c++11 -triple aarch64-linux-gnu -fclangir -emit-cir %s -o %t-linux.cir
// RUN: FileCheck --input-file=%t-linux.cir %s --check-prefixes=CIR-UNIQUE
// RUN: %clang_cc1 -std=c++11 -triple aarch64-linux-gnu -fclangir -emit-llvm %s -o %t-linux-cir.ll
// RUN: FileCheck --input-file=%t-linux-cir.ll %s --check-prefixes=LLVM-UNIQUE
// RUN: %clang_cc1 -std=c++11 -triple aarch64-linux-gnu -emit-llvm %s -o %t-linux.ll
// RUN: FileCheck --input-file=%t-linux.ll %s --check-prefixes=LLVM-UNIQUE

// On Apple ARM64, the RTTI is not required to be unique, so type_info objects
// of linkonce_odr types are demoted to hidden visibility, and the type name
// pointer gets its sign bit set to request string comparison. Types that are
// explicitly instantiated keep their default visibility, but still use string
// comparison. Other targets keep the type_info unique.

namespace std {
class type_info;
}

template <typename T> struct A {
  virtual void f() {}
};

template <typename T> struct B {
  virtual void f() {}
};
template struct B<int>;

// Explicit hidden visibility is not affected.
struct __attribute__((visibility("hidden"))) C {
  virtual void f();
};
void C::f() {}

const std::type_info *getA() { return &typeid(A<int>); }
const std::type_info *getB() { return &typeid(B<int>); }
const std::type_info *getC() { return &typeid(C); }

// CIR-DAG: cir.global hidden constant linkonce_odr dso_local @_ZTS1AIiE
// CIR-DAG: cir.global hidden constant linkonce_odr dso_local @_ZTI1AIiE = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv117__class_type_infoE, 16, inbounds true> : !cir.ptr<!u8i>, #cir.global_offset<@_ZTS1AIiE, -9223372036854775808> : !cir.ptr<!u8i>}>
// CIR-DAG: cir.global constant weak_odr @_ZTS1BIiE
// CIR-DAG: cir.global constant weak_odr @_ZTI1BIiE = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv117__class_type_infoE, 16, inbounds true> : !cir.ptr<!u8i>, #cir.global_offset<@_ZTS1BIiE, -9223372036854775808> : !cir.ptr<!u8i>}>
// CIR-DAG: cir.global hidden constant external dso_local @_ZTI1C = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv117__class_type_infoE, 16, inbounds true> : !cir.ptr<!u8i>, #cir.global_view<@_ZTS1C> : !cir.ptr<!u8i>}>

// LLVM-DAG: @_ZTS1AIiE = linkonce_odr hidden constant [6 x i8] c"1AIiE\00", align 1

// CIR does sign-bit as a byte offset from the name, classic does it as int
// arithmetic.  The lines are equivalent.
// LLVMCIR-DAG: @_ZTI1AIiE = linkonce_odr hidden constant { ptr, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv117__class_type_infoE, i64 16), ptr getelementptr (i8, ptr @_ZTS1AIiE, i64 -9223372036854775808) }, align 8
// OGCG-DAG: @_ZTI1AIiE = linkonce_odr hidden constant { ptr, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv117__class_type_infoE, i64 16), ptr inttoptr (i64 add (i64 ptrtoint (ptr @_ZTS1AIiE to i64), i64 -9223372036854775808) to ptr) }, align 8

// LLVMCIR-DAG: @_ZTI1BIiE = weak_odr constant { ptr, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv117__class_type_infoE, i64 16), ptr getelementptr (i8, ptr @_ZTS1BIiE, i64 -9223372036854775808) }, align 8
// OGCG-DAG: @_ZTI1BIiE = weak_odr constant { ptr, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv117__class_type_infoE, i64 16), ptr inttoptr (i64 add (i64 ptrtoint (ptr @_ZTS1BIiE to i64), i64 -9223372036854775808) to ptr) }, align 8

// LLVM-DAG: @_ZTS1BIiE = weak_odr constant [6 x i8] c"1BIiE\00", align 1
// LLVM-DAG: @_ZTI1C = hidden constant { ptr, ptr } {{.*}} ptr @_ZTS1C }

// CIR-UNIQUE-DAG: cir.global constant linkonce_odr comdat @_ZTI1AIiE = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv117__class_type_infoE, 16, inbounds true> : !cir.ptr<!u8i>, #cir.global_view<@_ZTS1AIiE> : !cir.ptr<!u8i>}>
// LLVM-UNIQUE-DAG: @_ZTI1AIiE = linkonce_odr constant { ptr, ptr } {{.*}} ptr @_ZTS1AIiE }
// LLVM-UNIQUE-DAG: @_ZTI1BIiE = weak_odr constant { ptr, ptr } {{.*}} ptr @_ZTS1BIiE }
