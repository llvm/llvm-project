// RUN: %clang_cc1 -triple x86_64-unknown-unknown -w -o - -emit-llvm %s | FileCheck %s -check-prefix=NO__ERRNO
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-unknown-unknown -w -o - -emit-llvm %s | FileCheck %s -check-prefix=NO__ERRNO %}
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -w -o - -emit-llvm -fmath-errno %s | FileCheck %s -check-prefix=HAS_ERRNO
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple x86_64-unknown-unknown -w -o - -emit-llvm -fmath-errno %s | FileCheck %s -check-prefix=HAS_ERRNO %}

// Test attributes and codegen of complex builtins.

void foo(float f) {
  __builtin_cabs(f);       __builtin_cabsf(f);      __builtin_cabsl(f);

// NO__ERRNO: call double @cabs({{.*}}) [[READNONE:#[0-9]+]]
// NO__ERRNO: call float @cabsf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @cabsl({{.*}}) [[WILLRETURN_NOT_READNONE:#[0-9]+]]
// HAS_ERRNO: call double @cabs({{.*}}) [[NOT_READNONE:#[0-9]+]]
// HAS_ERRNO: call float @cabsf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @cabsl({{.*}}) [[NOT_READNONE]]

  __builtin_cacos(f);      __builtin_cacosf(f);     __builtin_cacosl(f);

// NO__ERRNO: call { double, double } @cacos({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @cacosf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @cacosl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @cacos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @cacosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @cacosl({{.*}}) [[NOT_READNONE]]

  __builtin_cacosh(f);     __builtin_cacoshf(f);    __builtin_cacoshl(f);

// NO__ERRNO: call { double, double } @cacosh({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @cacoshf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @cacoshl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @cacosh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @cacoshf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @cacoshl({{.*}}) [[NOT_READNONE]]

  __builtin_carg(f);       __builtin_cargf(f);      __builtin_cargl(f);

// NO__ERRNO: call double @carg({{.*}}) [[READNONE]]
// NO__ERRNO: call float @cargf({{.*}}) [[READNONE]]
// NO__ERRNO: call x86_fp80 @cargl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call double @carg({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call float @cargf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call x86_fp80 @cargl({{.*}}) [[NOT_READNONE]]

  __builtin_casin(f);      __builtin_casinf(f);     __builtin_casinl(f);

// NO__ERRNO: call { double, double } @casin({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @casinf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @casinl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @casin({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @casinf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @casinl({{.*}}) [[NOT_READNONE]]

  __builtin_casinh(f);     __builtin_casinhf(f);    __builtin_casinhl(f); 

// NO__ERRNO: call { double, double } @casinh({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @casinhf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @casinhl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @casinh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @casinhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @casinhl({{.*}}) [[NOT_READNONE]]

  __builtin_catan(f);      __builtin_catanf(f);     __builtin_catanl(f); 

// NO__ERRNO: call { double, double } @catan({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @catanf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @catanl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @catan({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @catanf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @catanl({{.*}}) [[NOT_READNONE]]

  __builtin_catanh(f);     __builtin_catanhf(f);    __builtin_catanhl(f);

// NO__ERRNO: call { double, double } @catanh({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @catanhf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @catanhl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @catanh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @catanhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @catanhl({{.*}}) [[NOT_READNONE]]

  __builtin_ccos(f);       __builtin_ccosf(f);      __builtin_ccosl(f);

// NO__ERRNO: call { double, double } @ccos({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @ccosf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @ccosl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @ccos({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @ccosf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @ccosl({{.*}}) [[NOT_READNONE]]

  __builtin_ccosh(f);      __builtin_ccoshf(f);     __builtin_ccoshl(f);

// NO__ERRNO: call { double, double } @ccosh({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @ccoshf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @ccoshl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @ccosh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @ccoshf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @ccoshl({{.*}}) [[NOT_READNONE]]

  __builtin_cexp(f);       __builtin_cexpf(f);      __builtin_cexpl(f);

// NO__ERRNO: call { double, double } @cexp({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @cexpf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @cexpl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @cexp({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @cexpf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @cexpl({{.*}}) [[NOT_READNONE]]

  __builtin_cimag(f);      __builtin_cimagf(f);     __builtin_cimagl(f);

// NO__ERRNO-NOT: .cimag
// NO__ERRNO-NOT: @cimag
// HAS_ERRNO-NOT: .cimag
// HAS_ERRNO-NOT: @cimag

  __builtin_conj(f);       __builtin_conjf(f);      __builtin_conjl(f);

// NO__ERRNO-NOT: .conj
// NO__ERRNO-NOT: @conj
// HAS_ERRNO-NOT: .conj
// HAS_ERRNO-NOT: @conj

  __builtin_clog(f);       __builtin_clogf(f);      __builtin_clogl(f);

// NO__ERRNO: call { double, double } @clog({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @clogf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @clogl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @clog({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @clogf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @clogl({{.*}}) [[NOT_READNONE]]

  __builtin_cproj(f);      __builtin_cprojf(f);     __builtin_cprojl(f); 

// NO__ERRNO: call { double, double } @cproj({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @cprojf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @cprojl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @cproj({{.*}}) [[READNONE:#[0-9]+]]
// HAS_ERRNO: call <2 x float> @cprojf({{.*}}) [[READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @cprojl({{.*}}) [[WILLRETURN_NOT_READNONE:#[0-9]+]]

  __builtin_cpow(f,f);       __builtin_cpowf(f,f);      __builtin_cpowl(f,f);

// NO__ERRNO: call { double, double } @cpow({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @cpowf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @cpowl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @cpow({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @cpowf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @cpowl({{.*}}) [[NOT_READNONE]]

  __builtin_creal(f);      __builtin_crealf(f);     __builtin_creall(f);

// NO__ERRNO-NOT: .creal
// NO__ERRNO-NOT: @creal
// HAS_ERRNO-NOT: .creal
// HAS_ERRNO-NOT: @creal

  __builtin_csin(f);       __builtin_csinf(f);      __builtin_csinl(f);

// NO__ERRNO: call { double, double } @csin({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @csinf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @csinl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @csin({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @csinf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @csinl({{.*}}) [[NOT_READNONE]]

  __builtin_csinh(f);      __builtin_csinhf(f);     __builtin_csinhl(f);

// NO__ERRNO: call { double, double } @csinh({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @csinhf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @csinhl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @csinh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @csinhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @csinhl({{.*}}) [[NOT_READNONE]]

  __builtin_csqrt(f);      __builtin_csqrtf(f);     __builtin_csqrtl(f);  

// NO__ERRNO: call { double, double } @csqrt({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @csqrtf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @csqrtl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @csqrt({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @csqrtf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @csqrtl({{.*}}) [[NOT_READNONE]]

  __builtin_ctan(f);       __builtin_ctanf(f);      __builtin_ctanl(f);

// NO__ERRNO: call { double, double } @ctan({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @ctanf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @ctanl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @ctan({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @ctanf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @ctanl({{.*}}) [[NOT_READNONE]]

  __builtin_ctanh(f);      __builtin_ctanhf(f);     __builtin_ctanhl(f); 

// NO__ERRNO: call { double, double } @ctanh({{.*}}) [[READNONE]]
// NO__ERRNO: call <2 x float> @ctanhf({{.*}}) [[READNONE]]
// NO__ERRNO: call { x86_fp80, x86_fp80 } @ctanhl({{.*}}) [[WILLRETURN_NOT_READNONE]]
// HAS_ERRNO: call { double, double } @ctanh({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call <2 x float> @ctanhf({{.*}}) [[NOT_READNONE]]
// HAS_ERRNO: call { x86_fp80, x86_fp80 } @ctanhl({{.*}}) [[NOT_READNONE]]
};

// NO__ERRNO-DAG: attributes [[READNONE]] = { nounwind willreturn memory(none) }
// NO__ERRNO-DAG: attributes [[WILLRETURN_NOT_READNONE]] = { nounwind willreturn memory(argmem: readwrite) }
// HAS_ERRNO-DAG: attributes [[NOT_READNONE]] = { nounwind }
// HAS_ERRNO-DAG: attributes [[READNONE]] = { nounwind willreturn memory(none) }
// HAS_ERRNO-DAG: attributes [[WILLRETURN_NOT_READNONE]] = { nounwind willreturn memory(argmem: readwrite) }

