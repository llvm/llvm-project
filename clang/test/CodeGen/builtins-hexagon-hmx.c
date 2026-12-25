// RUN: %clang_cc1 -triple hexagon -target-cpu hexagonv83 -target-feature +hmx \
// RUN:   -emit-llvm -o - %s | FileCheck %s

// Test that each HMX builtin is lowered to the corresponding LLVM intrinsic.

// CHECK-LABEL: @test_M8_mxclracc_hf
// CHECK: call void @llvm.hexagon.M8.mxclracc.hf()
void test_M8_mxclracc_hf(void) {
  __builtin_HEXAGON_M8_mxclracc_hf();
}

// CHECK-LABEL: @test_M8_mxmem2_bias
// CHECK: call void @llvm.hexagon.M8.mxmem2.bias(ptr %{{[0-9]+}})
void test_M8_mxmem2_bias(void *a) {
  __builtin_HEXAGON_M8_mxmem2_bias(a);
}

// CHECK-LABEL: @test_M8_mxmem2_st_bias
// CHECK: call void @llvm.hexagon.M8.mxmem2.st.bias(ptr %{{[0-9]+}})
void test_M8_mxmem2_st_bias(void *a) {
  __builtin_HEXAGON_M8_mxmem2_st_bias(a);
}

// CHECK-LABEL: @test_M8_mxmem_blk_sm_act_hf
// CHECK: call void @llvm.hexagon.M8.mxmem.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_M8_mxmem_blk_sm_act_hf(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmem_blk_sm_act_hf(a, b);
}

// CHECK-LABEL: @test_M8_mxmem_sm_act_hf
// CHECK: call void @llvm.hexagon.M8.mxmem.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_M8_mxmem_sm_act_hf(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmem_sm_act_hf(a, b);
}

// CHECK-LABEL: @test_M8_mxmem_wei_hf
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_M8_mxmem_wei_hf(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmem_wei_hf(a, b);
}

// CHECK-LABEL: @test_M8_mxmemdp_wei_hf
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_M8_mxmemdp_wei_hf(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmemdp_wei_hf(a, b);
}

// CHECK-LABEL: @test_M8_mxmems_blk_sm_act_hf
// CHECK: call void @llvm.hexagon.M8.mxmems.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_M8_mxmems_blk_sm_act_hf(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmems_blk_sm_act_hf(a, b);
}

// CHECK-LABEL: @test_M8_cvt_rs_hf
// CHECK: call void @llvm.hexagon.M8.cvt.rs.hf(i32 %{{[0-9]+}})
void test_M8_cvt_rs_hf(int a) {
  __builtin_HEXAGON_M8_cvt_rs_hf(a);
}

// CHECK-LABEL: @test_M8_mxmem
// CHECK: call void @llvm.hexagon.M8.mxmem(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_M8_mxmem(void *a, int b) {
  __builtin_HEXAGON_M8_mxmem(a, b);
}

// Accumulator operations.
// CHECK-LABEL: @test_acc_ops(
// CHECK: call void @llvm.hexagon.M8.mxclracc()
// CHECK: call void @llvm.hexagon.M8.mxswap()
// CHECK: call void @llvm.hexagon.M8.mxswap.hf()
void test_acc_ops(void) {
  __builtin_HEXAGON_M8_mxclracc();
  __builtin_HEXAGON_M8_mxswap();
  __builtin_HEXAGON_M8_mxswap_hf();
}

// Bias load and store.
// CHECK-LABEL: @test_bias(
// CHECK: call void @llvm.hexagon.M8.mxmem.bias(ptr %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.st.bias(ptr %{{[0-9]+}})
void test_bias(void *p) {
  __builtin_HEXAGON_M8_mxmem_bias(p);
  __builtin_HEXAGON_M8_mxmem_st_bias(p);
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
  __builtin_HEXAGON_M8_mxcvtl_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtl_ub_r(p, a);
  __builtin_HEXAGON_M8_mxcvtl_sat_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtl_sat_ub_r(p, a);
  __builtin_HEXAGON_M8_mxcvtl_dm_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtl_dm_ub_r(p, a);
  __builtin_HEXAGON_M8_mxcvtl_dm_sat_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtl_dm_sat_ub_r(p, a);
  __builtin_HEXAGON_M8_mxcvtr_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtr_ub_r(p, a);
  __builtin_HEXAGON_M8_mxcvtr_sat_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtr_sat_ub_r(p, a);
  __builtin_HEXAGON_M8_mxcvtr_dm_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtr_dm_ub_r(p, a);
  __builtin_HEXAGON_M8_mxcvtr_dm_sat_ub(p, a);
  __builtin_HEXAGON_M8_mxcvtr_dm_sat_ub_r(p, a);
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
  __builtin_HEXAGON_M8_mxcvtl_sat_hf(p, a);
  __builtin_HEXAGON_M8_mxcvtl_sat_hf_r(p, a);
  __builtin_HEXAGON_M8_mxcvtl_sat_pos_hf(p, a);
  __builtin_HEXAGON_M8_mxcvtl_sat_pos_hf_r(p, a);
  __builtin_HEXAGON_M8_mxcvtr_sat_hf(p, a);
  __builtin_HEXAGON_M8_mxcvtr_sat_hf_r(p, a);
  __builtin_HEXAGON_M8_mxcvtr_sat_pos_hf(p, a);
  __builtin_HEXAGON_M8_mxcvtr_sat_pos_hf_r(p, a);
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
  __builtin_HEXAGON_M8_mxcvta_uh(p, a);
  __builtin_HEXAGON_M8_mxcvta_uh_r(p, a);
  __builtin_HEXAGON_M8_mxcvta_sat_uh(p, a);
  __builtin_HEXAGON_M8_mxcvta_sat_uh_r(p, a);
  __builtin_HEXAGON_M8_mxcvtb_uh(p, a);
  __builtin_HEXAGON_M8_mxcvtb_uh_r(p, a);
  __builtin_HEXAGON_M8_mxcvtb_sat_uh(p, a);
  __builtin_HEXAGON_M8_mxcvtb_sat_uh_r(p, a);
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
  __builtin_HEXAGON_M8_mxmem_blk_sm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmem_wei_sc(a, b);
  __builtin_HEXAGON_M8_mxmem_blk_dm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmem_sm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmem_dm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmemu_blk_sm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmemu_blk_dm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmemd_blk_sm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmemd_blk_dm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmems_blk_sm_act_ub(a, b);
  __builtin_HEXAGON_M8_mxmems_blk_dm_act_ub(a, b);
}

// Activation loads of half floats.
// CHECK-LABEL: @test_act_hf(
// CHECK: call void @llvm.hexagon.M8.mxmemu.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemd.blk.sm.act.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_act_hf(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmemu_blk_sm_act_hf(a, b);
  __builtin_HEXAGON_M8_mxmemd_blk_sm_act_hf(a, b);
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
  __builtin_HEXAGON_M8_mxmem_wei_b(a, b);
  __builtin_HEXAGON_M8_mxmema_wei_b(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_b(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_b(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_b(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_b(a, b);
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
  __builtin_HEXAGON_M8_mxmem_wei_b1(a, b);
  __builtin_HEXAGON_M8_mxmema_wei_b1(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_b1(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_b1(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_b1(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_b1(a, b);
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
  __builtin_HEXAGON_M8_mxmem_wei_c(a, b);
  __builtin_HEXAGON_M8_mxmema_wei_c(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_c(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_c(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_c(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_c(a, b);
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
  __builtin_HEXAGON_M8_mxmem_wei_n(a, b);
  __builtin_HEXAGON_M8_mxmema_wei_n(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_n(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_n(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_n(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_n(a, b);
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
  __builtin_HEXAGON_M8_mxmem_wei_sb1(a, b);
  __builtin_HEXAGON_M8_mxmema_wei_sb1(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_sb1(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_sb1(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_sb1(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_sb1(a, b);
}

// Weight loads of type sc.
// CHECK-LABEL: @test_wei_sc(
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.sc(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_sc(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmema_wei_sc(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_sc(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_sc(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_sc(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_sc(a, b);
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
  __builtin_HEXAGON_M8_mxmem_wei_sm(a, b);
  __builtin_HEXAGON_M8_mxmema_wei_sm(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_sm(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_sm(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_sm(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_sm(a, b);
}

// Weight loads of half floats.
// CHECK-LABEL: @test_wei_hf(
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.hf(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_hf(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmema_wei_hf(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_hf(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_hf(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_hf(a, b);
}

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
  __builtin_HEXAGON_M8_mxcvta_uh2x2(p, a);
  __builtin_HEXAGON_M8_mxcvta_uh2x2_r(p, a);
  __builtin_HEXAGON_M8_mxcvta_sat_uh2x2(p, a);
  __builtin_HEXAGON_M8_mxcvta_sat_uh2x2_r(p, a);
  __builtin_HEXAGON_M8_mxcvtb_uh2x2(p, a);
  __builtin_HEXAGON_M8_mxcvtb_uh2x2_r(p, a);
  __builtin_HEXAGON_M8_mxcvtb_sat_uh2x2(p, a);
  __builtin_HEXAGON_M8_mxcvtb_sat_uh2x2_r(p, a);
}

// Accumulator conversions.
// CHECK-LABEL: @test_cvt_rs(
// CHECK: call void @llvm.hexagon.M8.cvt.rs.ub(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.ub.sc0(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.ub.sc1(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x1(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x2(i32 %{{[0-9]+}})
void test_cvt_rs(int a) {
  __builtin_HEXAGON_M8_cvt_rs_ub(a);
  __builtin_HEXAGON_M8_cvt_rs_ub_sc0(a);
  __builtin_HEXAGON_M8_cvt_rs_ub_sc1(a);
  __builtin_HEXAGON_M8_cvt_rs_uh_2x1(a);
  __builtin_HEXAGON_M8_cvt_rs_uh_2x2(a);
}

// Conversion result stores.
// CHECK-LABEL: @test_mxmem_cvt(
// CHECK: call void @llvm.hexagon.M8.mxmem.2x2(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.cm(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxmem_cvt(void *p, int a) {
  __builtin_HEXAGON_M8_mxmem_2x2(p, a);
  __builtin_HEXAGON_M8_mxmem_cm(p, a);
}

// Weight loads of type n, 2x.
// CHECK-LABEL: @test_wei_n_2x(
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.n.2x(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_n_2x(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmem_wei_n_2x(a, b);
  __builtin_HEXAGON_M8_mxmema_wei_n_2x(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_n_2x(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_n_2x(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_n_2x(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_n_2x(a, b);
}

// Activation loads of 8-bit floats.
// CHECK-LABEL: @test_act_f8(
// CHECK: call void @llvm.hexagon.M8.mxmem.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemu.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemd.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.blk.sm.act.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_act_f8(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmem_blk_sm_act_f8(a, b);
  __builtin_HEXAGON_M8_mxmem_wei_f8(a, b);
  __builtin_HEXAGON_M8_mxmem_sm_act_f8(a, b);
  __builtin_HEXAGON_M8_mxmemu_blk_sm_act_f8(a, b);
  __builtin_HEXAGON_M8_mxmemd_blk_sm_act_f8(a, b);
  __builtin_HEXAGON_M8_mxmems_blk_sm_act_f8(a, b);
}

// Weight loads of 8-bit floats.
// CHECK-LABEL: @test_wei_f8(
// CHECK: call void @llvm.hexagon.M8.mxmema.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdi.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdp.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmemdr.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmems.wei.f8(i32 %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_wei_f8(unsigned int a, int b) {
  __builtin_HEXAGON_M8_mxmema_wei_f8(a, b);
  __builtin_HEXAGON_M8_mxmemdi_wei_f8(a, b);
  __builtin_HEXAGON_M8_mxmemdp_wei_f8(a, b);
  __builtin_HEXAGON_M8_mxmemdr_wei_f8(a, b);
  __builtin_HEXAGON_M8_mxmems_wei_f8(a, b);
}

// Conversion result stores, deep.
// CHECK-LABEL: @test_mxmem_cvt_deep(
// CHECK: call void @llvm.hexagon.M8.mxmem.deep(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.cm.deep(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxmem_cvt_deep(void *p, int a) {
  __builtin_HEXAGON_M8_mxmem_deep(p, a);
  __builtin_HEXAGON_M8_mxmem_cm_deep(p, a);
}

// Accumulator conversion to 8-bit floats.
// CHECK-LABEL: @test_cvt_f8(
// CHECK: call void @llvm.hexagon.M8.cvt.rs.f8(i32 %{{[0-9]+}})
void test_cvt_f8(int a) {
  __builtin_HEXAGON_M8_cvt_rs_f8(a);
}

// Conversion result stores of 8-bit floats.
// CHECK-LABEL: @test_mxmem_cvt_f8(
// CHECK: call void @llvm.hexagon.M8.mxmem.f8(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.mxmem.deep.f8(ptr %{{[0-9]+}}, i32 %{{[0-9]+}})
void test_mxmem_cvt_f8(void *p, int a) {
  __builtin_HEXAGON_M8_mxmem_f8(p, a);
  __builtin_HEXAGON_M8_mxmem_deep_f8(p, a);
}

// Accumulator conversions to unsigned halfwords, 2x1, scaled.
// CHECK-LABEL: @test_cvt_rs_uh_2x1_sc(
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc0(i32 %{{[0-9]+}})
// CHECK: call void @llvm.hexagon.M8.cvt.rs.uh.2x1.sc1(i32 %{{[0-9]+}})
void test_cvt_rs_uh_2x1_sc(int a) {
  __builtin_HEXAGON_M8_cvt_rs_uh_2x1_sc0(a);
  __builtin_HEXAGON_M8_cvt_rs_uh_2x1_sc1(a);
}

