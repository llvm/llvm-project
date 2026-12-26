// RUN: %clang_cc1 -triple x86_64-unknown-unknown -ffp-contract=on -emit-llvm -o - %s | FileCheck %s --check-prefix=ON
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -ffp-contract=off -emit-llvm -o - %s | FileCheck %s --check-prefix=OFF
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -ffp-contract=fast -emit-llvm -o - %s | FileCheck %s --check-prefix=FAST
// RUN: %clang_cc1 -triple x86_64-unknown-unknown -ffp-contract=on -ffp-exception-behavior=maytrap -emit-llvm -o - %s | FileCheck %s --check-prefix=STRICT

double _Complex muld(double _Complex a, double _Complex b) { return a * b; }

// ON-LABEL: define dso_local { double, double } @muld(
// ON:       %[[BD:.*]] = fmul double
// ON-NEXT:  %[[BC:.*]] = fmul double
// ON-NEXT:  %[[NEG_BD:.*]] = fneg double %[[BD]]
// ON-NEXT:  %[[RES_R:.*]] = call double @llvm.fmuladd.f64(double {{.*}}, double {{.*}}, double %[[NEG_BD]])
// ON-NEXT:  %[[RES_I:.*]] = call double @llvm.fmuladd.f64(double {{.*}}, double {{.*}}, double %[[BC]])
// ON:       fcmp uno double %[[RES_R]], {{.*}}
// ON:       fcmp uno double %[[RES_I]], {{.*}}
// ON:       call {{.*}} @__muldc3(
//
// OFF-LABEL: define dso_local { double, double } @muld(
// OFF:       %[[AC:.*]] = fmul double
// OFF-NEXT:  %[[BD:.*]] = fmul double
// OFF-NEXT:  %[[AD:.*]] = fmul double
// OFF-NEXT:  %[[BC:.*]] = fmul double
// OFF-NEXT:  %[[RES_R:.*]] = fsub double %[[AC]], %[[BD]]
// OFF-NEXT:  %[[RES_I:.*]] = fadd double %[[AD]], %[[BC]]
// OFF-NOT:   llvm.fmuladd
//
// FAST-LABEL: define dso_local { double, double } @muld(
// FAST:       %[[AC:.*]] = fmul contract double
// FAST-NEXT:  %[[BD:.*]] = fmul contract double
// FAST-NEXT:  %[[AD:.*]] = fmul contract double
// FAST-NEXT:  %[[BC:.*]] = fmul contract double
// FAST-NEXT:  %[[RES_R:.*]] = fsub contract double %[[AC]], %[[BD]]
// FAST-NEXT:  %[[RES_I:.*]] = fadd contract double %[[AD]], %[[BC]]
// FAST-NOT:   llvm.fmuladd
//
// STRICT-LABEL: define dso_local { double, double } @muld(
// STRICT:       %[[BD:.*]] = call double @llvm.experimental.constrained.fmul.f64(
// STRICT-NEXT:  %[[BC:.*]] = call double @llvm.experimental.constrained.fmul.f64(
// STRICT-NEXT:  %[[NEG_BD:.*]] = fneg double %[[BD]]
// STRICT-NEXT:  %[[RES_R:.*]] = call double @llvm.experimental.constrained.fmuladd.f64(double {{.*}}, double {{.*}}, double %[[NEG_BD]], metadata !"round.tonearest", metadata !"fpexcept.maytrap")
// STRICT-NEXT:  %[[RES_I:.*]] = call double @llvm.experimental.constrained.fmuladd.f64(double {{.*}}, double {{.*}}, double %[[BC]], metadata !"round.tonearest", metadata !"fpexcept.maytrap")
// STRICT:       call {{.*}} @__muldc3(
