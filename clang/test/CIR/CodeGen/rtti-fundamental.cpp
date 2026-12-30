// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir \
// RUN:   -fvisibility=hidden %s -o %t-hidden.cir
// RUN: FileCheck --check-prefix=CIR-HIDDEN --input-file=%t-hidden.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm \
// RUN:   -fvisibility=hidden %s -o %t-hidden-cir.ll
// RUN: FileCheck --check-prefix=LLVM-HIDDEN --input-file=%t-hidden-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm \
// RUN:   -fvisibility=hidden %s -o %t-hidden.ll
// RUN: FileCheck --check-prefix=LLVM-HIDDEN --input-file=%t-hidden.ll %s

namespace std {
class type_info {
public:
  virtual ~type_info();
};
} // namespace std

const std::type_info &getIntTypeInfo() { return typeid(int); }

namespace __cxxabiv1 {
struct __fundamental_type_info {
  virtual ~__fundamental_type_info();
};

__fundamental_type_info::~__fundamental_type_info() {}
} // namespace __cxxabiv1

// CIR-DAG: cir.global constant external @_ZTIi = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv123__fundamental_type_infoE, 16, inbounds true> : !cir.ptr<!u8i>, #cir.global_view<@_ZTSi> : !cir.ptr<!u8i>}> : !rec_anon_struct{{.*}} align(8)
// CIR-DAG: cir.global constant external @_ZTIPi = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv119__pointer_type_infoE, 16, inbounds true> : !cir.ptr<!u8i>, #cir.global_view<@_ZTSPi> : !cir.ptr<!u8i>, #cir.int<0> : !u32i, #cir.global_view<@_ZTIi> : !cir.ptr<!u8i>}> : !rec_anon_struct{{.*}} align(8)
// CIR-DAG: cir.global constant external @_ZTIPKi = #cir.typeinfo<{#cir.global_offset<@_ZTVN10__cxxabiv119__pointer_type_infoE, 16, inbounds true> : !cir.ptr<!u8i>, #cir.global_view<@_ZTSPKi> : !cir.ptr<!u8i>, #cir.int<1> : !u32i, #cir.global_view<@_ZTIi> : !cir.ptr<!u8i>}> : !rec_anon_struct{{.*}} align(8)
// CIR-DAG: cir.global constant external @_ZTIv =
// CIR-DAG: cir.global constant external @_ZTIDn =
// CIR-DAG: cir.global constant external @_ZTIDi =
// CIR: cir.func {{.*}}@_Z14getIntTypeInfov
// CIR:   cir.get_global @_ZTIi : !cir.ptr<!rec_anon_struct{{.*}}>

// CIR-HIDDEN: cir.global hidden constant external dso_local @_ZTIi =
// CIR-HIDDEN: cir.global hidden constant external dso_local @_ZTIPi =
// CIR-HIDDEN: cir.global hidden constant external dso_local @_ZTIPKi =

// LLVM-DAG: @_ZTIi = constant { ptr, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv123__fundamental_type_infoE, i64 16), ptr @_ZTSi }, align 8
// LLVM-DAG: @_ZTIPi = constant { ptr, ptr, i32, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv119__pointer_type_infoE, i64 16), ptr @_ZTSPi, i32 0, ptr @_ZTIi }, align 8
// LLVM-DAG: @_ZTIPKi = constant { ptr, ptr, i32, ptr } { ptr getelementptr inbounds{{( nuw)?}} (i8, ptr @_ZTVN10__cxxabiv119__pointer_type_infoE, i64 16), ptr @_ZTSPKi, i32 1, ptr @_ZTIi }, align 8
// LLVM-DAG: @_ZTIv = constant
// LLVM-DAG: @_ZTIDn = constant
// LLVM-DAG: @_ZTIDi = constant
// LLVM: define {{.*}}@_Z14getIntTypeInfov
// LLVM:   ret ptr @_ZTIi

// LLVM-HIDDEN-DAG: @_ZTIi = hidden constant
// LLVM-HIDDEN-DAG: @_ZTIPi = hidden constant
// LLVM-HIDDEN-DAG: @_ZTIPKi = hidden constant
