// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -emit-llvm %s -o %t-ogcg.ll
// RUN: FileCheck --input-file=%t-ogcg.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-cir %s -o %t-mingw.cir
// RUN: FileCheck --input-file=%t-mingw.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -fclangir -emit-llvm %s -o %t-mingw-cir.ll
// RUN: FileCheck --input-file=%t-mingw-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-w64-windows-gnu -emit-llvm %s -o %t-mingw-ogcg.ll
// RUN: FileCheck --input-file=%t-mingw-ogcg.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -regcall4 -fclangir -emit-cir %s -o %t-rc4.cir
// RUN: FileCheck --input-file=%t-rc4.cir %s --check-prefix=REGCALL4-CIR
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -regcall4 -fclangir -emit-llvm %s -o %t-rc4.ll
// RUN: FileCheck --input-file=%t-rc4.ll %s --check-prefix=REGCALL4
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -regcall4 -emit-llvm %s -o %t-rc4-ogcg.ll
// RUN: FileCheck --input-file=%t-rc4-ogcg.ll %s --check-prefix=REGCALL4
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fdefault-calling-conv=vectorcall -fclangir -emit-cir %s -o %t-default-vectorcall.cir
// RUN: FileCheck --input-file=%t-default-vectorcall.cir %s --check-prefix=DEFAULT-VECTORCALL-CIR
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fdefault-calling-conv=vectorcall -fclangir -emit-llvm %s -o %t-default-vectorcall-cir.ll
// RUN: FileCheck --input-file=%t-default-vectorcall-cir.ll %s --check-prefix=DEFAULT-VECTORCALL
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fdefault-calling-conv=vectorcall -emit-llvm %s -o %t-default-vectorcall-ogcg.ll
// RUN: FileCheck --input-file=%t-default-vectorcall-ogcg.ll %s --check-prefix=DEFAULT-VECTORCALL
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fdefault-calling-conv=regcall -fclangir -emit-cir %s -o %t-default-regcall.cir
// RUN: FileCheck --input-file=%t-default-regcall.cir %s --check-prefix=DEFAULT-REGCALL-CIR
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fdefault-calling-conv=regcall -fclangir -emit-llvm %s -o %t-default-regcall-cir.ll
// RUN: FileCheck --input-file=%t-default-regcall-cir.ll %s --check-prefix=DEFAULT-REGCALL
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -fdefault-calling-conv=regcall -emit-llvm %s -o %t-default-regcall-ogcg.ll
// RUN: FileCheck --input-file=%t-default-regcall-ogcg.ll %s --check-prefix=DEFAULT-REGCALL

int __cdecl decl_cdecl(int a);
int __stdcall decl_stdcall(int a);
int __fastcall decl_fastcall(int a);
int __thiscall decl_thiscall(int a);
int __attribute__((ms_abi)) decl_msabi(int a);
int __attribute__((sysv_abi)) decl_sysv(int a);
int __vectorcall decl_vectorcall(int a);
int __regcall decl_regcall(int a);
int __attribute__((preserve_most)) decl_pmost(int a);
int __attribute__((preserve_all)) decl_pall(int a);
int __attribute__((preserve_none)) decl_pnone(int a);

int __cdecl def_cdecl(int a) { return a; }
int __stdcall def_stdcall(int a) { return a; }
int __fastcall def_fastcall(int a) { return a; }
int __thiscall def_thiscall(int a) { return a; }
int __attribute__((ms_abi)) def_msabi(int a) { return a; }
int __attribute__((sysv_abi)) def_sysv(int a) { return a; }
int __vectorcall def_vectorcall(int a) { return a; }
int __regcall def_regcall(int a) { return a; }
int __attribute__((preserve_most)) def_pmost(int a) { return a; }
int __attribute__((preserve_all)) def_pall(int a) { return a; }
int __attribute__((preserve_none)) def_pnone(int a) { return a; }

int call_direct(int x) {
  int r = 0;
  r += decl_cdecl(x);
  r += decl_stdcall(x);
  r += decl_fastcall(x);
  r += decl_thiscall(x);
  r += decl_msabi(x);
  r += decl_sysv(x);
  r += decl_vectorcall(x);
  r += decl_regcall(x);
  r += decl_pmost(x);
  r += decl_pall(x);
  r += decl_pnone(x);
  return r;
}

typedef int (__cdecl *cdecl_fn)(int);
typedef int (__stdcall *stdcall_fn)(int);
typedef int (__fastcall *fastcall_fn)(int);
typedef int (__thiscall *thiscall_fn)(int);
typedef int (__attribute__((ms_abi)) *msabi_fn)(int);
typedef int (__attribute__((sysv_abi)) *sysv_fn)(int);
typedef int (__vectorcall *vectorcall_fn)(int);
typedef int (__regcall *regcall_fn)(int);
typedef int (__attribute__((preserve_most)) *pmost_fn)(int);
typedef int (__attribute__((preserve_all)) *pall_fn)(int);
typedef int (__attribute__((preserve_none)) *pnone_fn)(int);

int call_indirect(cdecl_fn f1, stdcall_fn f2, fastcall_fn f3, thiscall_fn f4,
                  msabi_fn f5, sysv_fn f6, vectorcall_fn f7, regcall_fn f8,
                  pmost_fn f9, pall_fn f10, pnone_fn f11, int x) {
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
  r += f10(x);
  r += f11(x);
  return r;
}

double __regcall rc16(double d1, double d2, double d3, double d4,
                      double d5, double d6, double d7, double d8,
                      double d9, double d10, double d11, double d12,
                      double d13, double d14, double d15, double d16) {
  return d16;
}

typedef double (__regcall *rc16_fn)(double, double, double, double,
                                    double, double, double, double,
                                    double, double, double, double,
                                    double, double, double, double);

double call_rc16(rc16_fn fp, double d) {
  return fp(d, d, d, d, d, d, d, d, d, d, d, d, d, d, d, d);
}

int decl_default(int a);

int call_default(int x) { return decl_default(x); }

// CIR: cir.func {{.*}}@def_cdecl({{.*}}) -> !s32i requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_stdcall({{.*}}) -> !s32i requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_fastcall({{.*}}) -> !s32i requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_thiscall({{.*}}) -> !s32i requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_msabi({{.*}}) -> !s32i requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_sysv({{.*}}) -> !s32i cc(x86_64_sysv) requires_call_conv_lowering
// CIR: cir.func {{.*}}@"\01def_vectorcall@@8"({{.*}}) -> !s32i cc(x86_vectorcall) requires_call_conv_lowering
// CIR: cir.func {{.*}}@__regcall3__def_regcall({{.*}}) -> !s32i cc(x86_regcall) requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_pmost({{.*}}) -> !s32i cc(preserve_most) requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_pall({{.*}}) -> !s32i cc(preserve_all) requires_call_conv_lowering
// CIR: cir.func {{.*}}@def_pnone({{.*}}) -> !s32i cc(preserve_none) requires_call_conv_lowering

// CIR: cir.func {{.*}}@call_direct(
// CIR:   cir.call @decl_cdecl(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_stdcall(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_fastcall(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_thiscall(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_msabi(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_sysv(%{{[^)]+}}) cc(x86_64_sysv) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @"\01decl_vectorcall@@8"(%{{[^)]+}}) cc(x86_vectorcall) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @__regcall3__decl_regcall(%{{[^)]+}}) cc(x86_regcall) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_pmost(%{{[^)]+}}) cc(preserve_most) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_pall(%{{[^)]+}}) cc(preserve_all) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_pnone(%{{[^)]+}}) cc(preserve_none) : (!s32i {llvm.noundef}) -> !s32i

// CIR: cir.func private dso_local @decl_cdecl(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_stdcall(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_fastcall(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_thiscall(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_msabi(!s32i {llvm.noundef}) -> !s32i requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_sysv(!s32i {llvm.noundef}) -> !s32i cc(x86_64_sysv) requires_call_conv_lowering
// CIR: cir.func private dso_local @"\01decl_vectorcall@@8"(!s32i {llvm.noundef}) -> !s32i cc(x86_vectorcall) requires_call_conv_lowering
// CIR: cir.func private dso_local @__regcall3__decl_regcall(!s32i {llvm.noundef}) -> !s32i cc(x86_regcall) requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_pmost(!s32i {llvm.noundef}) -> !s32i cc(preserve_most) requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_pall(!s32i {llvm.noundef}) -> !s32i cc(preserve_all) requires_call_conv_lowering
// CIR: cir.func private dso_local @decl_pnone(!s32i {llvm.noundef}) -> !s32i cc(preserve_none) requires_call_conv_lowering

// CIR: cir.func {{.*}}@call_indirect(
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(x86_64_sysv) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(x86_vectorcall) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(x86_regcall) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_most) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_all) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_none) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i

// LLVM-DAG: define dso_local i32 @def_cdecl(
// LLVM-DAG: define dso_local i32 @def_stdcall(
// LLVM-DAG: define dso_local i32 @def_fastcall(
// LLVM-DAG: define dso_local i32 @def_thiscall(
// LLVM-DAG: define dso_local i32 @def_msabi(
// LLVM-DAG: define dso_local x86_64_sysvcc i32 @def_sysv(
// LLVM-DAG: define dso_local x86_vectorcallcc i32 @"\01def_vectorcall@@8"(
// LLVM-DAG: define dso_local x86_regcallcc i32 @__regcall3__def_regcall(
// LLVM-DAG: define dso_local preserve_mostcc i32 @def_pmost(
// LLVM-DAG: define dso_local preserve_allcc i32 @def_pall(
// LLVM-DAG: define dso_local preserve_nonecc i32 @def_pnone(

// LLVM-LABEL: define dso_local i32 @call_direct(
// LLVM:   call i32 @decl_cdecl(i32 noundef %{{[^)]+}})
// LLVM:   call i32 @decl_stdcall(i32 noundef %{{[^)]+}})
// LLVM:   call i32 @decl_fastcall(i32 noundef %{{[^)]+}})
// LLVM:   call i32 @decl_thiscall(i32 noundef %{{[^)]+}})
// LLVM:   call i32 @decl_msabi(i32 noundef %{{[^)]+}})
// LLVM:   call x86_64_sysvcc i32 @decl_sysv(i32 noundef %{{[^)]+}})
// LLVM:   call x86_vectorcallcc i32 @"\01decl_vectorcall@@8"(i32 noundef %{{[^)]+}})
// LLVM:   call x86_regcallcc i32 @__regcall3__decl_regcall(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_mostcc i32 @decl_pmost(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_allcc i32 @decl_pall(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_nonecc i32 @decl_pnone(i32 noundef %{{[^)]+}})

// LLVM-DAG: declare {{(dso_local )?}}i32 @decl_cdecl(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}i32 @decl_stdcall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}i32 @decl_fastcall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}i32 @decl_thiscall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}i32 @decl_msabi(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}x86_64_sysvcc i32 @decl_sysv(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}x86_vectorcallcc i32 @"\01decl_vectorcall@@8"(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}x86_regcallcc i32 @__regcall3__decl_regcall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}preserve_mostcc i32 @decl_pmost(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}preserve_allcc i32 @decl_pall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}preserve_nonecc i32 @decl_pnone(i32 noundef)

// LLVM-LABEL: define dso_local i32 @call_indirect(
// LLVM:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call x86_64_sysvcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call x86_vectorcallcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call x86_regcallcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_mostcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_allcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_nonecc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})

// LLVM: define dso_local x86_regcallcc double @__regcall3__rc16(double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^)]+}})
// LLVM: call x86_regcallcc double %{{[^(]+}}(double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^,]+}}, double noundef %{{[^)]+}})

// LLVM-LABEL: define dso_local i32 @call_default(
// LLVM:   call i32 @decl_default(i32 noundef %{{[^)]+}})

// REGCALL4-CIR: module {{.*}}attributes {{{.*}}cir.regcall_v4
// REGCALL4: define dso_local x86_regcallcc i32 @__regcall4__def_regcall(
// REGCALL4: call x86_regcallcc i32 @__regcall4__decl_regcall(
// REGCALL4: declare {{(dso_local )?}}x86_regcallcc i32 @__regcall4__decl_regcall(
// REGCALL4: call x86_regcallcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// REGCALL4: !{{[0-9]+}} = !{i32 4, !"RegCallv4", i32 1}

// DEFAULT-VECTORCALL-CIR: cir.func {{.*}}@"\01call_default@@8"({{.*}}) -> !s32i cc(x86_vectorcall)
// DEFAULT-VECTORCALL-CIR:   cir.call @"\01decl_default@@8"(%{{[^)]+}}) cc(x86_vectorcall)
// DEFAULT-VECTORCALL-CIR: cir.func {{.*}}@"\01decl_default@@8"({{.*}}) -> !s32i cc(x86_vectorcall)

// DEFAULT-VECTORCALL: define dso_local x86_vectorcallcc i32 @"\01call_default@@8"(i32 noundef %{{[^)]+}})
// DEFAULT-VECTORCALL:   call x86_vectorcallcc i32 @"\01decl_default@@8"(i32 noundef %{{[^)]+}})
// DEFAULT-VECTORCALL: declare dso_local x86_vectorcallcc i32 @"\01decl_default@@8"(i32 noundef)

// DEFAULT-REGCALL-CIR: cir.func {{.*}}@__regcall3__call_default({{.*}}) -> !s32i cc(x86_regcall)
// DEFAULT-REGCALL-CIR:   cir.call @__regcall3__decl_default(%{{[^)]+}}) cc(x86_regcall)
// DEFAULT-REGCALL-CIR: cir.func {{.*}}@__regcall3__decl_default({{.*}}) -> !s32i cc(x86_regcall)

// DEFAULT-REGCALL: define dso_local x86_regcallcc i32 @__regcall3__call_default(i32 noundef %{{[^)]+}})
// DEFAULT-REGCALL:   call x86_regcallcc i32 @__regcall3__decl_default(i32 noundef %{{[^)]+}})
// DEFAULT-REGCALL: declare dso_local x86_regcallcc i32 @__regcall3__decl_default(i32 noundef)
