// RUN: %clang_cc1 -triple aarch64-pc-windows-msvc -fclangir -emit-cir %s -o %t-win.cir
// RUN: FileCheck --input-file=%t-win.cir %s --check-prefix=CIR-WIN
// RUN: %clang_cc1 -triple aarch64-pc-windows-msvc -fclangir -emit-llvm %s -o %t-win-cir.ll
// RUN: FileCheck --input-file=%t-win-cir.ll %s --check-prefix=LLVM-WIN
// RUN: %clang_cc1 -triple aarch64-pc-windows-msvc -emit-llvm %s -o %t-win-ogcg.ll
// RUN: FileCheck --input-file=%t-win-ogcg.ll %s --check-prefix=LLVM-WIN
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -DLINUX_AARCH64 -fclangir -emit-cir %s -o %t-lin.cir
// RUN: FileCheck --input-file=%t-lin.cir %s --check-prefix=CIR-LIN
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -DLINUX_AARCH64 -fclangir -emit-llvm %s -o %t-lin-cir.ll
// RUN: FileCheck --input-file=%t-lin-cir.ll %s --check-prefix=LLVM-LIN
// RUN: %clang_cc1 -triple aarch64-unknown-linux-gnu -DLINUX_AARCH64 -emit-llvm %s -o %t-lin-ogcg.ll
// RUN: FileCheck --input-file=%t-lin-ogcg.ll %s --check-prefix=LLVM-LIN

#ifndef LINUX_AARCH64

int __cdecl decl_cdecl(int a);
int __stdcall decl_stdcall(int a);
int __fastcall decl_fastcall(int a);
int __thiscall decl_thiscall(int a);
int __vectorcall decl_vectorcall(int a);
int __attribute__((ms_abi)) decl_msabi(int a);
int __attribute__((preserve_most)) decl_pmost(int a);
int __attribute__((preserve_all)) decl_pall(int a);
int __attribute__((preserve_none)) decl_pnone(int a);

int __cdecl def_cdecl(int a) { return a; }
int __stdcall def_stdcall(int a) { return a; }
int __fastcall def_fastcall(int a) { return a; }
int __thiscall def_thiscall(int a) { return a; }
int __vectorcall def_vectorcall(int a) { return a; }
int __attribute__((ms_abi)) def_msabi(int a) { return a; }
int __attribute__((preserve_most)) def_pmost(int a) { return a; }
int __attribute__((preserve_all)) def_pall(int a) { return a; }
int __attribute__((preserve_none)) def_pnone(int a) { return a; }

int call_direct(int x) {
  int r = 0;
  r += decl_cdecl(x);
  r += decl_stdcall(x);
  r += decl_fastcall(x);
  r += decl_thiscall(x);
  r += decl_vectorcall(x);
  r += decl_msabi(x);
  r += decl_pmost(x);
  r += decl_pall(x);
  r += decl_pnone(x);
  return r;
}

typedef int (__cdecl *cdecl_fn)(int);
typedef int (__stdcall *stdcall_fn)(int);
typedef int (__fastcall *fastcall_fn)(int);
typedef int (__thiscall *thiscall_fn)(int);
typedef int (__vectorcall *vectorcall_fn)(int);
typedef int (__attribute__((ms_abi)) *msabi_fn)(int);
typedef int (__attribute__((preserve_most)) *pmost_fn)(int);
typedef int (__attribute__((preserve_all)) *pall_fn)(int);
typedef int (__attribute__((preserve_none)) *pnone_fn)(int);

int call_indirect(cdecl_fn f1, stdcall_fn f2, fastcall_fn f3, thiscall_fn f4,
                  vectorcall_fn f5, msabi_fn f6, pmost_fn f7, pall_fn f8,
                  pnone_fn f9, int x) {
  int r = 0;
  r += f1(x);
  r += f2(x);
  r += f3(x);
  r += f4(x);
  r += f5(x);
  r += f6(x);
  r += f7(x);
  r += f8(x);
  r += f9(x);
  return r;
}

#else

int __attribute__((aarch64_vector_pcs)) decl_avpcs(int a);
int __attribute__((ms_abi)) decl_msabi(int a);
int __attribute__((preserve_most)) decl_pmost(int a);
int __attribute__((preserve_all)) decl_pall(int a);
int __attribute__((preserve_none)) decl_pnone(int a);

int __attribute__((aarch64_vector_pcs)) def_avpcs(int a) { return a; }
int __attribute__((ms_abi)) def_msabi(int a) { return a; }
int __attribute__((preserve_most)) def_pmost(int a) { return a; }
int __attribute__((preserve_all)) def_pall(int a) { return a; }
int __attribute__((preserve_none)) def_pnone(int a) { return a; }

int call_direct(int x) {
  int r = 0;
  r += decl_avpcs(x);
  r += decl_msabi(x);
  r += decl_pmost(x);
  r += decl_pall(x);
  r += decl_pnone(x);
  return r;
}

typedef int (__attribute__((aarch64_vector_pcs)) *avpcs_fn)(int);
typedef int (__attribute__((ms_abi)) *msabi_fn)(int);
typedef int (__attribute__((preserve_most)) *pmost_fn)(int);
typedef int (__attribute__((preserve_all)) *pall_fn)(int);
typedef int (__attribute__((preserve_none)) *pnone_fn)(int);

int call_indirect(avpcs_fn f1, msabi_fn f2, pmost_fn f3, pall_fn f4,
                  pnone_fn f5, int x) {
  int r = 0;
  r += f1(x);
  r += f2(x);
  r += f3(x);
  r += f4(x);
  r += f5(x);
  return r;
}

#endif

// CIR-WIN: cir.func {{.*}}@def_cdecl({{.*}}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_stdcall({{.*}}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_fastcall({{.*}}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_thiscall({{.*}}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_vectorcall({{.*}}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_msabi({{.*}}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_pmost({{.*}}) -> !s32i cc(preserve_most) requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_pall({{.*}}) -> !s32i cc(preserve_all) requires_call_conv_lowering
// CIR-WIN: cir.func {{.*}}@def_pnone({{.*}}) -> !s32i cc(preserve_none) requires_call_conv_lowering

// CIR-WIN: cir.func {{.*}}@call_direct(
// CIR-WIN:   cir.call @decl_cdecl(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_stdcall(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_fastcall(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_thiscall(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_vectorcall(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_msabi(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_pmost(%{{[^)]+}}) cc(preserve_most) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_pall(%{{[^)]+}}) cc(preserve_all) : (!s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call @decl_pnone(%{{[^)]+}}) cc(preserve_none) : (!s32i {llvm.noundef}) -> !s32i

// CIR-WIN: cir.func private dso_local @decl_cdecl(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_stdcall(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_fastcall(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_thiscall(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_vectorcall(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_msabi(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_pmost(!s32i {llvm.noundef}) -> !s32i cc(preserve_most) requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_pall(!s32i {llvm.noundef}) -> !s32i cc(preserve_all) requires_call_conv_lowering
// CIR-WIN: cir.func private dso_local @decl_pnone(!s32i {llvm.noundef}) -> !s32i cc(preserve_none) requires_call_conv_lowering

// CIR-WIN: cir.func {{.*}}@call_indirect(
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_most) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_all) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-WIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_none) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i

// LLVM-WIN-DAG: define dso_local i32 @def_cdecl(
// LLVM-WIN-DAG: define dso_local i32 @def_stdcall(
// LLVM-WIN-DAG: define dso_local i32 @def_fastcall(
// LLVM-WIN-DAG: define dso_local i32 @def_thiscall(
// LLVM-WIN-DAG: define dso_local i32 @def_vectorcall(
// LLVM-WIN-DAG: define dso_local i32 @def_msabi(
// LLVM-WIN-DAG: define dso_local preserve_mostcc i32 @def_pmost(
// LLVM-WIN-DAG: define dso_local preserve_allcc i32 @def_pall(
// LLVM-WIN-DAG: define dso_local preserve_nonecc i32 @def_pnone(

// LLVM-WIN-LABEL: define dso_local i32 @call_direct(
// LLVM-WIN:   call i32 @decl_cdecl(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 @decl_stdcall(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 @decl_fastcall(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 @decl_thiscall(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 @decl_vectorcall(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 @decl_msabi(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call preserve_mostcc i32 @decl_pmost(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call preserve_allcc i32 @decl_pall(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call preserve_nonecc i32 @decl_pnone(i32 noundef %{{[^)]+}})

// LLVM-WIN-DAG: declare {{(dso_local )?}}i32 @decl_cdecl(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}i32 @decl_stdcall(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}i32 @decl_fastcall(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}i32 @decl_thiscall(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}i32 @decl_vectorcall(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}i32 @decl_msabi(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}preserve_mostcc i32 @decl_pmost(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}preserve_allcc i32 @decl_pall(i32 noundef)
// LLVM-WIN-DAG: declare {{(dso_local )?}}preserve_nonecc i32 @decl_pnone(i32 noundef)

// LLVM-WIN-LABEL: define dso_local i32 @call_indirect(
// LLVM-WIN:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call preserve_mostcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call preserve_allcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-WIN:   call preserve_nonecc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})

// CIR-LIN: cir.func {{.*}}@def_avpcs({{.*}}) -> !s32i cc(aarch64_vector_pcs) attributes
// CIR-LIN: cir.func {{.*}}@def_msabi({{.*}}) -> !s32i cc(win64) attributes
// CIR-LIN: cir.func {{.*}}@def_pmost({{.*}}) -> !s32i cc(preserve_most) attributes
// CIR-LIN: cir.func {{.*}}@def_pall({{.*}}) -> !s32i cc(preserve_all) attributes
// CIR-LIN: cir.func {{.*}}@def_pnone({{.*}}) -> !s32i cc(preserve_none) attributes

// CIR-LIN: cir.func {{.*}}@call_direct(
// CIR-LIN:   cir.call @decl_avpcs(%{{[^)]+}}) cc(aarch64_vector_pcs) : (!s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call @decl_msabi(%{{[^)]+}}) cc(win64) : (!s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call @decl_pmost(%{{[^)]+}}) cc(preserve_most) : (!s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call @decl_pall(%{{[^)]+}}) cc(preserve_all) : (!s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call @decl_pnone(%{{[^)]+}}) cc(preserve_none) : (!s32i {llvm.noundef}) -> !s32i

// CIR-LIN: cir.func private @decl_avpcs(!s32i {llvm.noundef}) -> !s32i cc(aarch64_vector_pcs)
// CIR-LIN: cir.func private @decl_msabi(!s32i {llvm.noundef}) -> !s32i cc(win64)
// CIR-LIN: cir.func private @decl_pmost(!s32i {llvm.noundef}) -> !s32i cc(preserve_most)
// CIR-LIN: cir.func private @decl_pall(!s32i {llvm.noundef}) -> !s32i cc(preserve_all)
// CIR-LIN: cir.func private @decl_pnone(!s32i {llvm.noundef}) -> !s32i cc(preserve_none)

// CIR-LIN: cir.func {{.*}}@call_indirect(
// CIR-LIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(aarch64_vector_pcs) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(win64) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_most) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_all) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR-LIN:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_none) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i

// LLVM-LIN-DAG: define dso_local aarch64_vector_pcs i32 @def_avpcs(
// LLVM-LIN-DAG: define dso_local win64cc i32 @def_msabi(
// LLVM-LIN-DAG: define dso_local preserve_mostcc i32 @def_pmost(
// LLVM-LIN-DAG: define dso_local preserve_allcc i32 @def_pall(
// LLVM-LIN-DAG: define dso_local preserve_nonecc i32 @def_pnone(

// LLVM-LIN-LABEL: define dso_local i32 @call_direct(
// LLVM-LIN:   call aarch64_vector_pcs i32 @decl_avpcs(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call win64cc i32 @decl_msabi(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call preserve_mostcc i32 @decl_pmost(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call preserve_allcc i32 @decl_pall(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call preserve_nonecc i32 @decl_pnone(i32 noundef %{{[^)]+}})

// LLVM-LIN-DAG: declare {{(dso_local )?}}aarch64_vector_pcs i32 @decl_avpcs(i32 noundef)
// LLVM-LIN-DAG: declare {{(dso_local )?}}win64cc i32 @decl_msabi(i32 noundef)
// LLVM-LIN-DAG: declare {{(dso_local )?}}preserve_mostcc i32 @decl_pmost(i32 noundef)
// LLVM-LIN-DAG: declare {{(dso_local )?}}preserve_allcc i32 @decl_pall(i32 noundef)
// LLVM-LIN-DAG: declare {{(dso_local )?}}preserve_nonecc i32 @decl_pnone(i32 noundef)

// LLVM-LIN-LABEL: define dso_local i32 @call_indirect(
// LLVM-LIN:   call aarch64_vector_pcs i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call win64cc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call preserve_mostcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call preserve_allcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM-LIN:   call preserve_nonecc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
