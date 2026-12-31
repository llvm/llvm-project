// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

// -----

llvm.func @mbarrier_arrive_ret_check(%barrier: !llvm.ptr<7>) {
  // expected-error @below {{mbarrier in shared_cluster space cannot return any value}}
  %0 = nvvm.mbarrier.arrive %barrier : !llvm.ptr<7> -> i64
  llvm.return
}

// -----

llvm.func @mbarrier_arrive_invalid_scope(%barrier: !llvm.ptr<7>) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  %0 = nvvm.mbarrier.arrive %barrier  scope = gpu : !llvm.ptr<7> -> i64
  llvm.return
}

// -----

llvm.func @mbarrier_arrive_drop_ret_check(%barrier: !llvm.ptr<7>) {
  // expected-error @below {{mbarrier in shared_cluster space cannot return any value}}
  %0 = nvvm.mbarrier.arrive_drop %barrier : !llvm.ptr<7> -> i64
  llvm.return
}

// -----

llvm.func @mbarrier_arrive_drop_invalid_scope(%barrier: !llvm.ptr<7>) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  %0 = nvvm.mbarrier.arrive_drop %barrier  scope = gpu : !llvm.ptr<7> -> i64
  llvm.return
}

// -----

llvm.func @mbarrier_expect_tx_scope(%barrier: !llvm.ptr<7>, %tx_count: i32) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  nvvm.mbarrier.expect_tx %barrier, %tx_count  scope = gpu : !llvm.ptr<7>, i32
  llvm.return
}

// -----

llvm.func @mbarrier_complete_tx_scope(%barrier: !llvm.ptr<3>, %tx_count: i32) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  nvvm.mbarrier.complete_tx %barrier, %tx_count  scope = sys : !llvm.ptr<3>, i32
  llvm.return
}

// -----

llvm.func @mbarrier_arr_expect_tx(%barrier: !llvm.ptr<3>, %tx_count: i32) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  %1 = nvvm.mbarrier.arrive.expect_tx %barrier, %tx_count  scope = gpu : !llvm.ptr<3>, i32 -> i64
  llvm.return
}

// -----

llvm.func @mbarrier_arr_expect_tx_cluster(%barrier: !llvm.ptr<7>, %tx_count: i32) {
  // expected-error @below {{mbarrier in shared_cluster space cannot return any value}}
  %1 = nvvm.mbarrier.arrive.expect_tx %barrier, %tx_count  scope = cta : !llvm.ptr<7>, i32 -> i64
  llvm.return
}

// -----

llvm.func @init_mbarrier_arrive_expect_tx_asm_ret(%barrier : !llvm.ptr<3>, %txcount : i32, %pred : i1) {
  // expected-error @below {{return-value is not supported when using predicate}}
  %1 = nvvm.mbarrier.arrive.expect_tx %barrier, %txcount, predicate = %pred : !llvm.ptr<3>, i32, i1 -> i64 
  llvm.return
}

// -----

llvm.func @init_mbarrier_arrive_expect_tx_asm_relaxed(%barrier : !llvm.ptr<3>, %txcount : i32, %pred : i1) {
  // expected-error @below {{mbarrier with relaxed semantics is not supported when using predicate}}
  nvvm.mbarrier.arrive.expect_tx %barrier, %txcount, predicate = %pred  relaxed = true : !llvm.ptr<3>, i32, i1
  llvm.return
}

// -----

llvm.func @init_mbarrier_arrive_expect_tx_asm_cta(%barrier : !llvm.ptr<3>, %txcount : i32, %pred : i1) {
  // expected-error @below {{mbarrier scope must be CTA when using predicate}}
  nvvm.mbarrier.arrive.expect_tx %barrier, %txcount, predicate = %pred  scope = cluster : !llvm.ptr<3>, i32, i1
  llvm.return
}

// -----

llvm.func @init_mbarrier_arrive_expect_tx_asm_cluster(%barrier : !llvm.ptr<7>, %txcount : i32, %pred : i1) {
  // expected-error @below {{mbarrier in shared_cluster space is not supported when using predicate}}
  nvvm.mbarrier.arrive.expect_tx %barrier, %txcount, predicate = %pred : !llvm.ptr<7>, i32, i1
  llvm.return
}

// -----

llvm.func @mbarrier_arr_drop_expect_tx(%barrier: !llvm.ptr<3>, %tx_count: i32) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  %1 = nvvm.mbarrier.arrive_drop.expect_tx %barrier, %tx_count  scope = gpu : !llvm.ptr<3>, i32 -> i64
  llvm.return
}

// -----

llvm.func @mbarrier_arr_drop_expect_tx_cluster(%barrier: !llvm.ptr<7>, %tx_count: i32) {
  // expected-error @below {{mbarrier in shared_cluster space cannot return any value}}
  %1 = nvvm.mbarrier.arrive_drop.expect_tx %barrier, %tx_count  scope = cta : !llvm.ptr<7>, i32 -> i64
  llvm.return
}

// -----

llvm.func @mbarrier_test_wait(%barrier: !llvm.ptr<3>, %phase: i32) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  %1 = nvvm.mbarrier.test.wait %barrier, %phase  scope = gpu : !llvm.ptr<3>, i32 -> i1
  llvm.return
}

// -----

llvm.func @mbarrier_try_wait(%barrier: !llvm.ptr<3>, %phase: i32) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  %1 = nvvm.mbarrier.try_wait %barrier, %phase  scope = sys : !llvm.ptr<3>, i32 -> i1
  llvm.return
}

// -----

llvm.func @mbarrier_try_wait_with_timelimit(%barrier: !llvm.ptr<3>, %phase: i32, %ticks: i32) {
  // expected-error @below {{mbarrier scope must be either CTA or Cluster}}
  %1 = nvvm.mbarrier.try_wait %barrier, %phase, %ticks  scope = gpu : !llvm.ptr<3>, i32, i32 -> i1
  llvm.return
}

// -----

llvm.func @mbarrier_init_layout_too_large(%barrier: !llvm.ptr<3>, %count: i32) {
  // expected-error @below {{attribute 'layout' failed to satisfy constraint: 32-bit signless integer attribute whose minimum value is 0 whose maximum value is 1}}
  nvvm.mbarrier.init %barrier, %count layout = 2 : !llvm.ptr<3>, i32
  llvm.return
}

// -----

llvm.func @mbarrier_init_layout_negative(%barrier: !llvm.ptr<3>, %count: i32) {
  // expected-error @below {{attribute 'layout' failed to satisfy constraint: 32-bit signless integer attribute whose minimum value is 0 whose maximum value is 1}}
  nvvm.mbarrier.init %barrier, %count layout = -1 : !llvm.ptr<3>, i32
  llvm.return
}

// -----

llvm.func @mbarrier_check_layout_too_large(%barrier: !llvm.ptr<3>) {
  // expected-error @below {{attribute 'layout' failed to satisfy constraint: 32-bit signless integer attribute whose minimum value is 0 whose maximum value is 1}}
  %0 = nvvm.mbarrier.check_layout %barrier layout = 2 : !llvm.ptr<3> -> i1
  llvm.return
}

// -----

llvm.func @mbarrier_check_layout_negative(%barrier: !llvm.ptr<3>) {
  // expected-error @below {{attribute 'layout' failed to satisfy constraint: 32-bit signless integer attribute whose minimum value is 0 whose maximum value is 1}}
  %0 = nvvm.mbarrier.check_layout %barrier layout = -1 : !llvm.ptr<3> -> i1
  llvm.return
}

// -----

llvm.func @invalid_expect_tx_cta(%bar: !llvm.ptr<3>, %count: i32, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.expect_tx %bar, %count multicast_mask = %mask : !llvm.ptr<3>, i32, i32
  llvm.return
}

// -----

llvm.func @invalid_complete_tx_cta(%bar: !llvm.ptr<3>, %count: i32, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.complete_tx %bar, %count multicast_mask = %mask : !llvm.ptr<3>, i32, i32
  llvm.return
}

// -----

llvm.func @invalid_arrive_cta(%bar: !llvm.ptr<3>, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive %bar multicast_mask = %mask : !llvm.ptr<3>
  llvm.return
}

// -----

llvm.func @invalid_arrive_generic(%bar: !llvm.ptr, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive %bar multicast_mask = %mask : !llvm.ptr
  llvm.return
}

// -----

llvm.func @invalid_arrive_drop_cta(%bar: !llvm.ptr<3>, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive_drop %bar multicast_mask = %mask : !llvm.ptr<3>
  llvm.return
}

// -----

llvm.func @invalid_arrive_drop_generic(%bar: !llvm.ptr, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive_drop %bar multicast_mask = %mask : !llvm.ptr
  llvm.return
}

// -----

llvm.func @invalid_arrive_expect_tx_cta(%bar: !llvm.ptr<3>, %count: i32, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive.expect_tx %bar, %count multicast_mask = %mask : !llvm.ptr<3>, i32, i32
  llvm.return
}

// -----

llvm.func @invalid_arrive_expect_tx_generic(%bar: !llvm.ptr, %count: i32, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive.expect_tx %bar, %count multicast_mask = %mask : !llvm.ptr, i32, i32
  llvm.return
}

// -----

llvm.func @invalid_arrive_drop_expect_tx_cta(%bar: !llvm.ptr<3>, %count: i32, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive_drop.expect_tx %bar, %count multicast_mask = %mask : !llvm.ptr<3>, i32, i32
  llvm.return
}

// -----

llvm.func @invalid_arrive_drop_expect_tx_generic(%bar: !llvm.ptr, %count: i32, %mask: i32) {
  // expected-error @below {{multicast requires shared::cluster address space}}
  nvvm.mbarrier.arrive_drop.expect_tx %bar, %count multicast_mask = %mask : !llvm.ptr, i32, i32
  llvm.return
}

// -----

llvm.func @invalid_multicast_predicate(%bar: !llvm.ptr<7>, %count: i32, %mask: i32, %pred: i1) {
  // expected-error @below {{mbarrier in shared_cluster space is not supported when using predicate}}
  nvvm.mbarrier.arrive.expect_tx %bar, %count, predicate = %pred multicast_mask = %mask : !llvm.ptr<7>, i32, i32, i1
  llvm.return
}

// -----

// expected-note @below {{prior use here}}
llvm.func @invalid_mask_i16(%bar: !llvm.ptr<7>, %mask: i16) {
  // expected-error @below {{use of value '%mask' expects different type than prior uses}}
  nvvm.mbarrier.arrive %bar multicast_mask = %mask : !llvm.ptr<7>
  llvm.return
}

// -----

// expected-note @below {{prior use here}}
llvm.func @invalid_mask_i64(%bar: !llvm.ptr<7>, %mask: i64) {
  // expected-error @below {{use of value '%mask' expects different type than prior uses}}
  nvvm.mbarrier.arrive %bar multicast_mask = %mask : !llvm.ptr<7>
  llvm.return
}

// -----

llvm.func @test_wait_conditional_state(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{conditional-phase waits require an i32 phase parity operand}}
  %0 = nvvm.mbarrier.test.wait %bar, %state phase = conditional : !llvm.ptr<3>, i64 -> i1
  llvm.return
}

// -----

llvm.func @try_wait_conditional_state(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{conditional-phase waits require an i32 phase parity operand}}
  %0 = nvvm.mbarrier.try_wait %bar, %state phase = conditional : !llvm.ptr<3>, i64 -> i1
  llvm.return
}

// -----

llvm.func @test_wait_conditional_pair(%bar: !llvm.ptr<3>, %phase: i32) {
  // expected-error @below {{only primary-phase waits may return a struct}}
  %0 = nvvm.mbarrier.test.wait %bar, %phase phase = conditional : !llvm.ptr<3>, i32 -> !llvm.struct<(i1, i1)>
  llvm.return
}

// -----

llvm.func @try_wait_conditional_pair(%bar: !llvm.ptr<3>, %phase: i32) {
  // expected-error @below {{only primary-phase waits may return a struct}}
  %0 = nvvm.mbarrier.try_wait %bar, %phase phase = conditional : !llvm.ptr<3>, i32 -> !llvm.struct<(i1, i1)>
  llvm.return
}

// -----

llvm.func @test_wait_unqualified_triple(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{only primary-phase waits may return a struct}}
  %0 = nvvm.mbarrier.test.wait %bar, %state : !llvm.ptr<3>, i64 -> !llvm.struct<(i1, i1, i32)>
  llvm.return
}

// -----

llvm.func @try_wait_unqualified_triple(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{only primary-phase waits may return a struct}}
  %0 = nvvm.mbarrier.try_wait %bar, %state : !llvm.ptr<3>, i64 -> !llvm.struct<(i1, i1, i32)>
  llvm.return
}

// -----

llvm.func @test_wait_primary_invalid_body(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{primary-phase struct result must be !llvm.struct<(i1, i1)> or !llvm.struct<(i1, i1, i32)>}}
  %0 = nvvm.mbarrier.test.wait %bar, %state phase = primary : !llvm.ptr<3>, i64 -> !llvm.struct<(i1, i8)>
  llvm.return
}

// -----

llvm.func @try_wait_primary_invalid_body(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{primary-phase struct result must be !llvm.struct<(i1, i1)> or !llvm.struct<(i1, i1, i32)>}}
  %0 = nvvm.mbarrier.try_wait %bar, %state phase = primary : !llvm.ptr<3>, i64 -> !llvm.struct<(i1, i1, i64)>
  llvm.return
}

// -----

llvm.func @test_wait_primary_packed(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{primary-phase struct result must be !llvm.struct<(i1, i1)> or !llvm.struct<(i1, i1, i32)>}}
  %0 = nvvm.mbarrier.test.wait %bar, %state phase = primary : !llvm.ptr<3>, i64 -> !llvm.struct<packed (i1, i1, i32)>
  llvm.return
}

// -----

llvm.func @try_wait_primary_identified(%bar: !llvm.ptr<3>, %state: i64) {
  // expected-error @below {{primary-phase struct result must be !llvm.struct<(i1, i1)> or !llvm.struct<(i1, i1, i32)>}}
  %0 = nvvm.mbarrier.try_wait %bar, %state phase = primary : !llvm.ptr<3>, i64 -> !llvm.struct<"try_wait_report", (i1, i1, i32)>
  llvm.return
}

// -----

llvm.func @try_wait_conditional_shared_cluster_pointer(%bar: !llvm.ptr<7>, %phase: i32) {
  // expected-error @below {{operand #0 must be LLVM pointer in address space 0 or LLVM pointer in address space 3}}
  %0 = nvvm.mbarrier.try_wait %bar, %phase scope = cluster phase = conditional : !llvm.ptr<7>, i32 -> i1
  llvm.return
}
