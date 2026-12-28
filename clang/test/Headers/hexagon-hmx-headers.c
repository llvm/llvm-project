// RUN: %clang_cc1 -O0 -internal-isystem %S/../../lib/Headers/ \
// RUN:   -target-cpu hexagonv83 -triple hexagon-unknown-elf \
// RUN:   -target-feature +hmx -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -O0 -internal-isystem %S/../../lib/Headers/ \
// RUN:   -target-cpu hexagonv73 -triple hexagon-unknown-elf \
// RUN:   -target-feature +hmx -emit-llvm -o - %s | FileCheck %s --check-prefix=V73

#include <hmx_hexagon_protos.h>

// CHECK-LABEL: @test_Q6_mxclracc_hf
// CHECK: call void @llvm.hexagon.M8.mxclracc.hf()
void test_Q6_mxclracc_hf(void) {
  Q6_mxclracc_hf();
}

// CHECK-LABEL: @test_Q6_bias_mxmem2_A
// CHECK: call void @llvm.hexagon.M8.mxmem2.bias(ptr %{{[0-9]+}})
void test_Q6_bias_mxmem2_A(void *rs) {
  Q6_bias_mxmem2_A(rs);
}

// CHECK-LABEL: @test_Q6_mxmem2_bias_A
// CHECK: call void @llvm.hexagon.M8.mxmem2.st.bias(ptr %{{[0-9]+}})
void test_Q6_mxmem2_bias_A(void *rs) {
  Q6_mxmem2_bias_A(rs);
}

// CHECK-LABEL: @test_Q6_activation_hf_mxmem_RR(
// CHECK: call void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_Q6_activation_hf_mxmem_RR(unsigned int rs, int rt) {
  Q6_activation_hf_mxmem_RR(rs, rt);
}

// CHECK-LABEL: @test_Q6_activation_hf_mxmem_RR_deep(
// CHECK: call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_Q6_activation_hf_mxmem_RR_deep(unsigned int rs, int rt) {
  Q6_activation_hf_mxmem_RR_deep(rs, rt);
}

// CHECK-LABEL: @test_Q6_weight_hf_mxmem_RR(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_Q6_weight_hf_mxmem_RR(unsigned int rs, int rt) {
  Q6_weight_hf_mxmem_RR(rs, rt);
}

// CHECK-LABEL: @test_Q6_weight_hf_mxmem_RR_deep(
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_Q6_weight_hf_mxmem_RR_deep(unsigned int rs, int rt) {
  Q6_weight_hf_mxmem_RR_deep(rs, rt);
}

// CHECK-LABEL: @test_Q6_activation_hf_mxmem_RR_single(
// CHECK: call void @llvm.hexagon.M8.mxmems.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_Q6_activation_hf_mxmem_RR_single(unsigned int rs, int rt) {
  Q6_activation_hf_mxmem_RR_single(rs, rt);
}

// CHECK-LABEL: @test_Q6_cvt_hf_acc_R(
// CHECK: call void @llvm.hexagon.M8.cvt.rs.hf(i32 %{{[0-9]+}})
void test_Q6_cvt_hf_acc_R(int rs) {
  Q6_cvt_hf_acc_R(rs);
}

// CHECK-LABEL: @test_Q6_mxmem_cvt_RR(
// CHECK: call void @llvm.hexagon.M8.mxmem(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_Q6_mxmem_cvt_RR(void *rs, int rt) {
  Q6_mxmem_cvt_RR(rs, rt);
}

#if __HMX_ARCH__ >= 68
// Accumulator operations.
// CHECK-LABEL: @test_acc_ops(
// V73-LABEL: @test_acc_ops(
// CHECK: call void @llvm.hexagon.M8.mxclracc()
// CHECK: call void @llvm.hexagon.M8.mxswap()
// CHECK: call void @llvm.hexagon.M8.mxswap.hf()
void test_acc_ops(void) {
  Q6_mxclracc();
  Q6_mxswapacc();
  Q6_mxswapacc_hf();
}

#endif

#if __HMX_ARCH__ >= 68
// Bias load and store.
// CHECK-LABEL: @test_bias(
// CHECK: call void @llvm.hexagon.M8.mxmem.bias(ptr %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.st.bias(ptr %{{[0-9]+}})
void test_bias(void *p) {
  Q6_bias_mxmem_A(p);
  Q6_mxmem_bias_A(p);
}

// Accumulator conversions to unsigned bytes.
// CHECK-LABEL: @test_mxcvt_ub(
// CHECK: call void @llvm.hexagon.M8.mxcvtl.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.sat.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.sat.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.dm.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.dm.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.dm.sat.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.dm.sat.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.sat.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.sat.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.dm.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.dm.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.dm.sat.ub(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.dm.sat.ub.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxcvt_ub(void *p, int a) {
  Q6_mxmem_AR_before_ub(p, a);
  Q6_mxmem_AR_before_retain_ub(p, a);
  Q6_mxmem_AR_before_sat_ub(p, a);
  Q6_mxmem_AR_before_retain_sat_ub(p, a);
  Q6_mxmem_AR_before_cm_ub(p, a);
  Q6_mxmem_AR_before_retain_cm_ub(p, a);
  Q6_mxmem_AR_before_cm_sat_ub(p, a);
  Q6_mxmem_AR_before_retain_cm_sat_ub(p, a);
  Q6_mxmem_AR_after_ub(p, a);
  Q6_mxmem_AR_after_retain_ub(p, a);
  Q6_mxmem_AR_after_sat_ub(p, a);
  Q6_mxmem_AR_after_retain_sat_ub(p, a);
  Q6_mxmem_AR_after_cm_ub(p, a);
  Q6_mxmem_AR_after_retain_cm_ub(p, a);
  Q6_mxmem_AR_after_cm_sat_ub(p, a);
  Q6_mxmem_AR_after_retain_cm_sat_ub(p, a);
}

// Accumulator conversions to half floats.
// CHECK-LABEL: @test_mxcvt_hf(
// CHECK: call void @llvm.hexagon.M8.mxcvtl.sat.hf(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.sat.hf.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.sat.pos.hf(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtl.sat.pos.hf.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.sat.hf(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.sat.hf.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.sat.pos.hf(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtr.sat.pos.hf.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxcvt_hf(void *p, int a) {
  Q6_mxmem_AR_before_hf(p, a);
  Q6_mxmem_AR_before_retain_hf(p, a);
  Q6_mxmem_AR_before_pos_hf(p, a);
  Q6_mxmem_AR_before_retain_pos_hf(p, a);
  Q6_mxmem_AR_after_hf(p, a);
  Q6_mxmem_AR_after_retain_hf(p, a);
  Q6_mxmem_AR_after_pos_hf(p, a);
  Q6_mxmem_AR_after_retain_pos_hf(p, a);
}

// Accumulator conversions to unsigned halfwords, 2x1.
// CHECK-LABEL: @test_mxcvt_uh(
// CHECK: call void @llvm.hexagon.M8.mxcvta.uh(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvta.uh.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvta.sat.uh(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvta.sat.uh.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.uh(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.uh.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.sat.uh(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.sat.uh.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxcvt_uh(void *p, int a) {
  Q6_mxmem_AR_after_uh_2x1(p, a);
  Q6_mxmem_AR_after_retain_uh_2x1(p, a);
  Q6_mxmem_AR_after_sat_uh_2x1(p, a);
  Q6_mxmem_AR_after_retain_sat_uh_2x1(p, a);
  Q6_mxmem_AR_before_uh_2x1(p, a);
  Q6_mxmem_AR_before_retain_uh_2x1(p, a);
  Q6_mxmem_AR_before_sat_uh_2x1(p, a);
  Q6_mxmem_AR_before_retain_sat_uh_2x1(p, a);
}

// Activation loads of unsigned bytes.
// CHECK-LABEL: @test_act_ub(
// CHECK: call void @llvm.hexagon.M8.mxmem.blk.sm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.blk.dm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.sm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.dm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemu.blk.sm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemu.blk.dm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemd.blk.sm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemd.blk.dm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.blk.sm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.blk.dm.act.ub(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_act_ub(unsigned int a, int b) {
  Q6_activation_ub_mxmem_RR(a, b);
  Q6_weight_sc_mxmem_RR(a, b);
  Q6_activation_ub_mxmem_RR_cm(a, b);
  Q6_activation_ub_mxmem_RR_deep(a, b);
  Q6_activation_ub_mxmem_RR_deep_cm(a, b);
  Q6_activation_ub_mxmem_RR_above(a, b);
  Q6_activation_ub_mxmem_RR_above_cm(a, b);
  Q6_activation_ub_mxmem_RR_dilate(a, b);
  Q6_activation_ub_mxmem_RR_dilate_cm(a, b);
  Q6_activation_ub_mxmem_RR_single(a, b);
  Q6_activation_ub_mxmem_RR_single_cm(a, b);
}

// Activation loads of half floats.
// CHECK-LABEL: @test_act_hf(
// CHECK: call void @llvm.hexagon.M8.mxmemu.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemd.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_act_hf(unsigned int a, int b) {
  Q6_activation_hf_mxmem_RR_above(a, b);
  Q6_activation_hf_mxmem_RR_dilate(a, b);
}

// Weight loads of type b.
// CHECK-LABEL: @test_wei_b(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.b(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.b(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.b(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.b(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.b(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.b(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_b(unsigned int a, int b) {
  Q6_weight_b_mxmem_RR(a, b);
  Q6_weight_b_mxmem_RR_after(a, b);
  Q6_weight_b_mxmem_RR_dilate(a, b);
  Q6_weight_b_mxmem_RR_deep(a, b);
  Q6_weight_b_mxmem_RR_drop(a, b);
  Q6_weight_b_mxmem_RR_single(a, b);
}

// Weight loads of type b1.
// CHECK-LABEL: @test_wei_b1(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.b1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.b1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.b1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.b1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.b1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.b1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_b1(unsigned int a, int b) {
  Q6_weight_ubit_mxmem_RR(a, b);
  Q6_weight_ubit_mxmem_RR_after(a, b);
  Q6_weight_ubit_mxmem_RR_dilate(a, b);
  Q6_weight_ubit_mxmem_RR_deep(a, b);
  Q6_weight_ubit_mxmem_RR_drop(a, b);
  Q6_weight_ubit_mxmem_RR_single(a, b);
}

// Weight loads of type c.
// CHECK-LABEL: @test_wei_c(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.c(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.c(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.c(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.c(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.c(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.c(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_c(unsigned int a, int b) {
  Q6_weight_c_mxmem_RR(a, b);
  Q6_weight_c_mxmem_RR_after(a, b);
  Q6_weight_c_mxmem_RR_dilate(a, b);
  Q6_weight_c_mxmem_RR_deep(a, b);
  Q6_weight_c_mxmem_RR_drop(a, b);
  Q6_weight_c_mxmem_RR_single(a, b);
}

// Weight loads of type n.
// CHECK-LABEL: @test_wei_n(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.n(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.n(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.n(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.n(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.n(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.n(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_n(unsigned int a, int b) {
  Q6_weight_n_mxmem_RR(a, b);
  Q6_weight_n_mxmem_RR_after(a, b);
  Q6_weight_n_mxmem_RR_dilate(a, b);
  Q6_weight_n_mxmem_RR_deep(a, b);
  Q6_weight_n_mxmem_RR_drop(a, b);
  Q6_weight_n_mxmem_RR_single(a, b);
}

// Weight loads of type sb1.
// CHECK-LABEL: @test_wei_sb1(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.sb1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.sb1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.sb1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.sb1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.sb1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.sb1(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_sb1(unsigned int a, int b) {
  Q6_weight_sbit_mxmem_RR(a, b);
  Q6_weight_sbit_mxmem_RR_after(a, b);
  Q6_weight_sbit_mxmem_RR_dilate(a, b);
  Q6_weight_sbit_mxmem_RR_deep(a, b);
  Q6_weight_sbit_mxmem_RR_drop(a, b);
  Q6_weight_sbit_mxmem_RR_single(a, b);
}

// Weight loads of type sc.
// CHECK-LABEL: @test_wei_sc(
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_sc(unsigned int a, int b) {
  Q6_weight_sc_mxmem_RR_after(a, b);
  Q6_weight_sc_mxmem_RR_dilate(a, b);
  Q6_weight_sc_mxmem_RR_deep(a, b);
  Q6_weight_sc_mxmem_RR_drop(a, b);
  Q6_weight_sc_mxmem_RR_single(a, b);
}

// Weight loads of type sm.
// CHECK-LABEL: @test_wei_sm(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.sm(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.sm(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.sm(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.sm(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.sm(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.sm(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_sm(unsigned int a, int b) {
  Q6_weight_sm_mxmem_RR(a, b);
  Q6_weight_sm_mxmem_RR_after(a, b);
  Q6_weight_sm_mxmem_RR_dilate(a, b);
  Q6_weight_sm_mxmem_RR_deep(a, b);
  Q6_weight_sm_mxmem_RR_drop(a, b);
  Q6_weight_sm_mxmem_RR_single(a, b);
}

// Weight loads of half floats.
// CHECK-LABEL: @test_wei_hf(
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_hf(unsigned int a, int b) {
  Q6_weight_hf_mxmem_RR_after(a, b);
  Q6_weight_hf_mxmem_RR_dilate(a, b);
  Q6_weight_hf_mxmem_RR_drop(a, b);
  Q6_weight_hf_mxmem_RR_single(a, b);
}

#endif

#if __HMX_ARCH__ >= 69
// Accumulator conversions to unsigned halfwords, 2x2.
// CHECK-LABEL: @test_mxcvt_uh2x2(
// CHECK: call void @llvm.hexagon.M8.mxcvta.uh2x2(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvta.uh2x2.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvta.sat.uh2x2(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvta.sat.uh2x2.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.uh2x2(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.uh2x2.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.sat.uh2x2(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxcvtb.sat.uh2x2.r(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxcvt_uh2x2(void *p, int a) {
  Q6_mxmem_AR_after_uh_2x2(p, a);
  Q6_mxmem_AR_after_retain_uh_2x2(p, a);
  Q6_mxmem_AR_after_sat_uh_2x2(p, a);
  Q6_mxmem_AR_after_retain_sat_uh_2x2(p, a);
  Q6_mxmem_AR_before_uh_2x2(p, a);
  Q6_mxmem_AR_before_retain_uh_2x2(p, a);
  Q6_mxmem_AR_before_sat_uh_2x2(p, a);
  Q6_mxmem_AR_before_retain_sat_uh_2x2(p, a);
}

#endif

#if __HMX_ARCH__ >= 73
// Accumulator conversions.
// CHECK-LABEL: @test_cvt_rs(
// V73-LABEL: @test_cvt_rs(
// CHECK: call void @llvm.hexagon.M8.cvt.rs.ub(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.ub.sc0(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.ub.sc1(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x1(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x2(i32 %{{[0-9]+}})
void test_cvt_rs(int a) {
  Q6_cvt_ub_acc_R(a);
  Q6_cvt_ub_acc_R_sc0(a);
  Q6_cvt_ub_acc_R_sc1(a);
  Q6_cvt_uh_acc_R_2x1(a);
  Q6_cvt_uh_acc_R_2x2(a);
}

// Conversion result stores.
// CHECK-LABEL: @test_mxmem_cvt(
// CHECK: call void @llvm.hexagon.M8.mxmem.2x2(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.cm(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxmem_cvt(void *p, int a) {
  Q6_mxmem_cvt_RR_2x2(p, a);
  Q6_mxmem_cvt_RR_cm(p, a);
}

// Weight loads of type n, 2x.
// CHECK-LABEL: @test_wei_n_2x(
// V73-LABEL: @test_wei_n_2x(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_n_2x(unsigned int a, int b) {
  Q6_weight_n_mxmem_RR_2x(a, b);
  Q6_weight_n_mxmem_RR_2x_after(a, b);
  Q6_weight_n_mxmem_RR_2x_dilate(a, b);
  Q6_weight_n_mxmem_RR_2x_deep(a, b);
  Q6_weight_n_mxmem_RR_2x_drop(a, b);
  Q6_weight_n_mxmem_RR_2x_single(a, b);
}

// Intrinsics for HMX v79 and later must not be available on v73.
// V73-NOT: @test_act_f8(
// V73-NOT: @test_wei_f8(
// V73-NOT: @test_mxmem_cvt_deep(
// V73-NOT: @test_cvt_f8(
// V73-NOT: @test_mxmem_cvt_f8(
// V73-NOT: @test_cvt_rs_uh_2x1_sc(
#endif

#if __HMX_ARCH__ >= 79
// Activation loads of 8-bit floats.
// CHECK-LABEL: @test_act_f8(
// CHECK: call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemu.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemd.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_act_f8(unsigned int a, int b) {
  Q6_activation_f8_mxmem_RR(a, b);
  Q6_weight_f8_mxmem_RR(a, b);
  Q6_activation_f8_mxmem_RR_deep(a, b);
  Q6_activation_f8_mxmem_RR_above(a, b);
  Q6_activation_f8_mxmem_RR_dilate(a, b);
  Q6_activation_f8_mxmem_RR_single(a, b);
}

// Weight loads of 8-bit floats.
// CHECK-LABEL: @test_wei_f8(
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_f8(unsigned int a, int b) {
  Q6_weight_f8_mxmem_RR_after(a, b);
  Q6_weight_f8_mxmem_RR_dilate(a, b);
  Q6_weight_f8_mxmem_RR_deep(a, b);
  Q6_weight_f8_mxmem_RR_drop(a, b);
  Q6_weight_f8_mxmem_RR_single(a, b);
}

// Conversion result stores, deep.
// CHECK-LABEL: @test_mxmem_cvt_deep(
// CHECK: call void @llvm.hexagon.M8.mxmem.deep(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.cm.deep(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxmem_cvt_deep(void *p, int a) {
  Q6_mxmem_cvt_RR_deep(p, a);
  Q6_mxmem_cvt_RR_cm_deep(p, a);
}

#endif

#if __HMX_ARCH__ >= 81
// Accumulator conversion to 8-bit floats.
// CHECK-LABEL: @test_cvt_f8(
// CHECK: call void @llvm.hexagon.M8.cvt.rs.f8(i32 %{{[0-9]+}})
void test_cvt_f8(int a) {
  Q6_cvt_f8_acc_R(a);
}

// Conversion result stores of 8-bit floats.
// CHECK-LABEL: @test_mxmem_cvt_f8(
// CHECK: call void @llvm.hexagon.M8.mxmem.f8(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.deep.f8(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxmem_cvt_f8(void *p, int a) {
  Q6_mxmem_cvt_RR_f8(p, a);
  Q6_mxmem_cvt_RR_deep_f8(p, a);
}

#endif

#if __HMX_ARCH__ >= 83
// Accumulator conversions to unsigned halfwords, 2x1, scaled.
// CHECK-LABEL: @test_cvt_rs_uh_2x1_sc(
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc0(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc1(i32 %{{[0-9]+}})
void test_cvt_rs_uh_2x1_sc(int a) {
  Q6_cvt_uh_acc_R_2x1_sc0(a);
  Q6_cvt_uh_acc_R_2x1_sc1(a);
}

#endif

