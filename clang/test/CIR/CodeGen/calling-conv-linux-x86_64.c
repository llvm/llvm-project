// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-ogcg.ll
// RUN: FileCheck --input-file=%t-ogcg.ll %s --check-prefix=LLVM

int __attribute__((ms_abi)) decl_msabi(int a);
int __attribute__((sysv_abi)) decl_sysv(int a);
int __attribute__((vectorcall)) decl_vectorcall(int a);
int __attribute__((regcall)) decl_regcall(int a);
int __attribute__((preserve_most)) decl_pmost(int a);
int __attribute__((preserve_all)) decl_pall(int a);
int __attribute__((preserve_none)) decl_pnone(int a);

int __attribute__((ms_abi)) def_msabi(int a) { return a; }
int __attribute__((sysv_abi)) def_sysv(int a) { return a; }
int __attribute__((vectorcall)) def_vectorcall(int a) { return a; }
int __attribute__((regcall)) def_regcall(int a) { return a; }
int __attribute__((preserve_most)) def_pmost(int a) { return a; }
int __attribute__((preserve_all)) def_pall(int a) { return a; }
int __attribute__((preserve_none)) def_pnone(int a) { return a; }

int call_direct(int x) {
  int r = 0;
  r += decl_msabi(x);
  r += decl_sysv(x);
  r += decl_vectorcall(x);
  r += decl_regcall(x);
  r += decl_pmost(x);
  r += decl_pall(x);
  r += decl_pnone(x);
  return r;
}

typedef int (__attribute__((ms_abi)) *msabi_fn)(int);
typedef int (__attribute__((sysv_abi)) *sysv_fn)(int);
typedef int (__attribute__((vectorcall)) *vectorcall_fn)(int);
typedef int (__attribute__((regcall)) *regcall_fn)(int);
typedef int (__attribute__((preserve_most)) *pmost_fn)(int);
typedef int (__attribute__((preserve_all)) *pall_fn)(int);
typedef int (__attribute__((preserve_none)) *pnone_fn)(int);

int call_indirect(msabi_fn f1, sysv_fn f2, vectorcall_fn f3, regcall_fn f4,
                  pmost_fn f5, pall_fn f6, pnone_fn f7, int x) {
  int r = 0;
  r += f1(x);
  r += f2(x);
  r += f3(x);
  r += f4(x);
  r += f5(x);
  r += f6(x);
  r += f7(x);
  return r;
}

int __attribute__((regcall)) decl_regcall_narrow(signed char a);

int call_regcall_narrow(int x, unsigned short y,
                        int (__attribute__((regcall)) *fp)(unsigned short)) {
  int r = decl_regcall_narrow((signed char)x);
  r += fp(y);
  return r;
}

int __attribute__((regcall)) def_regcall_6th_narrow(int a1, int a2, int a3,
                                                    int a4, int a5,
                                                    signed char a6) {
  return a1 + a6;
}

int call_regcall_6th_narrow(int x) {
  return def_regcall_6th_narrow(1, 2, 3, 4, 5, (signed char)x);
}

struct Pair {
  double a;
  double b;
};

struct Pair __attribute__((vectorcall)) def_vectorcall_pair(struct Pair p) {
  return p;
}

struct Pair call_vectorcall_pair(struct Pair p) {
  return def_vectorcall_pair(p);
}

int redecl(int a) __attribute__((ms_abi));
int redecl(int a);
int redecl(int a) { return a; }

int call_redecl(int x) { return redecl(x); }

typedef int (*plain_fn)(int);

msabi_fn take_address(void) { return decl_msabi; }

int call_cast_pointer(plain_fn fp, int x) { return ((msabi_fn)fp)(x); }

// CIR: cir.func {{.*}}@def_msabi({{.*}}) -> !s32i cc(win64) attributes
// CIR: cir.func {{.*}}@def_sysv({{.*}}) -> !s32i attributes
// CIR: cir.func {{.*}}@def_vectorcall({{.*}}) -> !s32i cc(x86_vectorcall) attributes
// CIR: cir.func {{.*}}@__regcall3__def_regcall({{.*}}) -> !s32i cc(x86_regcall) attributes
// CIR: cir.func {{.*}}@def_pmost({{.*}}) -> !s32i cc(preserve_most) attributes
// CIR: cir.func {{.*}}@def_pall({{.*}}) -> !s32i cc(preserve_all) attributes
// CIR: cir.func {{.*}}@def_pnone({{.*}}) -> !s32i cc(preserve_none) attributes

// CIR: cir.func {{.*}}@call_direct(
// CIR:   cir.call @decl_msabi(%{{[^)]+}}) cc(win64) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_sysv(%{{[^)]+}}) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_vectorcall(%{{[^)]+}}) cc(x86_vectorcall) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @__regcall3__decl_regcall(%{{[^)]+}}) cc(x86_regcall) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_pmost(%{{[^)]+}}) cc(preserve_most) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_pall(%{{[^)]+}}) cc(preserve_all) : (!s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call @decl_pnone(%{{[^)]+}}) cc(preserve_none) : (!s32i {llvm.noundef}) -> !s32i

// CIR: cir.func private @decl_msabi(!s32i {llvm.noundef}) -> !s32i cc(win64)
// CIR: cir.func private @decl_sysv(!s32i {llvm.noundef}) -> !s32i attributes
// CIR: cir.func private @decl_vectorcall(!s32i {llvm.noundef}) -> !s32i cc(x86_vectorcall)
// CIR: cir.func private @__regcall3__decl_regcall(!s32i {llvm.noundef}) -> !s32i cc(x86_regcall)
// CIR: cir.func private @decl_pmost(!s32i {llvm.noundef}) -> !s32i cc(preserve_most)
// CIR: cir.func private @decl_pall(!s32i {llvm.noundef}) -> !s32i cc(preserve_all)
// CIR: cir.func private @decl_pnone(!s32i {llvm.noundef}) -> !s32i cc(preserve_none)

// CIR: cir.func {{.*}}@call_indirect(
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(win64) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(x86_vectorcall) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(x86_regcall) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_most) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_all) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(preserve_none) : (!cir.ptr<!cir.func<(!s32i) -> !s32i>>, !s32i {llvm.noundef}) -> !s32i

// CIR: cir.func {{.*}}@call_regcall_narrow(
// CIR:   cir.call @__regcall3__decl_regcall_narrow(%{{[^)]+}}) cc(x86_regcall) : (!s8i {llvm.noundef, llvm.signext}) -> !s32i
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(x86_regcall) : (!cir.ptr<!cir.func<(!u16i) -> !s32i>>, !u16i {llvm.noundef, llvm.zeroext}) -> !s32i

// LLVM-DAG: define dso_local win64cc i32 @def_msabi(
// LLVM-DAG: define dso_local i32 @def_sysv(
// LLVM-DAG: define dso_local x86_vectorcallcc i32 @def_vectorcall(
// LLVM-DAG: define dso_local x86_regcallcc i32 @__regcall3__def_regcall(
// LLVM-DAG: define dso_local preserve_mostcc i32 @def_pmost(
// LLVM-DAG: define dso_local preserve_allcc i32 @def_pall(
// LLVM-DAG: define dso_local preserve_nonecc i32 @def_pnone(

// LLVM-LABEL: define dso_local i32 @call_direct(
// LLVM:   call win64cc i32 @decl_msabi(i32 noundef %{{[^)]+}})
// LLVM:   call i32 @decl_sysv(i32 noundef %{{[^)]+}})
// LLVM:   call x86_vectorcallcc i32 @decl_vectorcall(i32 noundef %{{[^)]+}})
// LLVM:   call x86_regcallcc i32 @__regcall3__decl_regcall(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_mostcc i32 @decl_pmost(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_allcc i32 @decl_pall(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_nonecc i32 @decl_pnone(i32 noundef %{{[^)]+}})

// LLVM-DAG: declare {{(dso_local )?}}win64cc i32 @decl_msabi(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}i32 @decl_sysv(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}x86_vectorcallcc i32 @decl_vectorcall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}x86_regcallcc i32 @__regcall3__decl_regcall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}preserve_mostcc i32 @decl_pmost(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}preserve_allcc i32 @decl_pall(i32 noundef)
// LLVM-DAG: declare {{(dso_local )?}}preserve_nonecc i32 @decl_pnone(i32 noundef)

// LLVM-LABEL: define dso_local i32 @call_indirect(
// LLVM:   call win64cc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call x86_vectorcallcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call x86_regcallcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_mostcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_allcc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
// LLVM:   call preserve_nonecc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})

// LLVM-LABEL: define dso_local i32 @call_regcall_narrow(
// LLVM:   call x86_regcallcc i32 @__regcall3__decl_regcall_narrow(i8 noundef signext %{{[^)]+}})
// LLVM:   call x86_regcallcc i32 %{{[^(]+}}(i16 noundef zeroext %{{[^)]+}})

// LLVM-LABEL: define dso_local x86_regcallcc i32 @__regcall3__def_regcall_6th_narrow(i32 noundef %{{[^,]+}}, i32 noundef %{{[^,]+}}, i32 noundef %{{[^,]+}}, i32 noundef %{{[^,]+}}, i32 noundef %{{[^,]+}}, i8 noundef %{{[^)]+}})

// LLVM-LABEL: define dso_local i32 @call_regcall_6th_narrow(
// LLVM:   call x86_regcallcc i32 @__regcall3__def_regcall_6th_narrow(i32 noundef 1, i32 noundef 2, i32 noundef 3, i32 noundef 4, i32 noundef 5, i8 noundef signext %{{[^)]+}})

// LLVM-LABEL: define dso_local x86_vectorcallcc { double, double } @def_vectorcall_pair(double %{{[^,]+}}, double %{{[^)]+}})

// LLVM-LABEL: define dso_local { double, double } @call_vectorcall_pair(
// LLVM:   call x86_vectorcallcc { double, double } @def_vectorcall_pair(double %{{[^,]+}}, double %{{[^)]+}})

// CIR: cir.func {{.*}}@redecl({{.*}}) -> !s32i cc(win64)

// CIR-LABEL: cir.func {{.*}}@call_redecl(
// CIR:   cir.call @redecl(%{{[^)]+}}) cc(win64)

// CIR-LABEL: cir.func {{.*}}@take_address(
// CIR:   cir.get_global @decl_msabi : !cir.ptr<!cir.func<(!s32i) -> !s32i>>

// CIR-LABEL: cir.func {{.*}}@call_cast_pointer(
// CIR:   cir.call %{{[^(]+}}(%{{[^)]+}}) cc(win64)

// LLVM: define dso_local win64cc i32 @redecl(i32 noundef %{{[^)]+}})

// LLVM-LABEL: define dso_local i32 @call_redecl(
// LLVM:   call win64cc i32 @redecl(i32 noundef %{{[^)]+}})

// LLVM-LABEL: define dso_local ptr @take_address()
// LLVM:   ret ptr @decl_msabi

// LLVM-LABEL: define dso_local i32 @call_cast_pointer(
// LLVM:   call win64cc i32 %{{[^(]+}}(i32 noundef %{{[^)]+}})
