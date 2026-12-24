; REQUIRES: asserts
; RUN: llc -mtriple=amdgpu9.50-amd-amdhsa -stop-after=machine-scheduler \
; RUN:   -debug-only=machine-scheduler -store-sequencing-max-frontier-size=0 \
; RUN:   -filetype=null %s 2>&1 | FileCheck %s

define i32 @lds_store_unordered_with_global_stores(ptr addrspace(1) %g, ptr addrspace(1) %h, ptr addrspace(3) %d, ptr addrspace(3) %e, ptr %f, i32 %v) {
; CHECK-LABEL: lds_store_unordered_with_global_stores:%bb.0
; CHECK:       Promoting SU([[D:[0-9]+]]) to sequencing store
; CHECK:       Promoting SU([[F:[0-9]+]]) to sequencing store
; CHECK:       Promoting SU([[G:[0-9]+]]) to sequencing store
; CHECK:       Promoting SU({{[0-9]+}}) to sequencing store
; CHECK:       Promoting SU({{[0-9]+}}) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU({{[0-9]+}}): GLOBAL_STORE_DWORD {{.*}} :: (store (s32) into %ir.h, addrspace 1)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[G]]): Ord Latency=0 Barrier
; CHECK-NEXT:    SU([[L:[0-9]+]]): Ord Latency=1 Barrier
; CHECK-NEXT:    SU([[F]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[L]]): {{.*}} = GLOBAL_LOAD_DWORD {{.*}} :: (load (s32) from %ir.g, addrspace 1)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data
; CHECK-NEXT:    SU([[G]]): Ord Latency=0 Barrier
; CHECK-NEXT:    SU([[F]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU({{[0-9]+}}): DS_WRITE_B32_gfx9 {{.*}} :: (store (s32) into %ir.d, addrspace 3)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[D]]): Ord Latency=1 Barrier
; CHECK-NEXT:    SU([[F]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[G]]): GLOBAL_STORE_DWORD {{.*}} :: (store (s32) into %ir.g.gep.1, addrspace 1)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[D]]): Ord Latency=1 Barrier
; CHECK-NEXT:    SU([[F]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[F]]): FLAT_STORE_DWORD {{.*}} :: (store (s32) into %ir.f)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[D]]): Ord Latency=1 Barrier
; CHECK-NEXT:    SU([[D]]): Ord Latency=1 Memory
; CHECK-NOT:     Ord
; CHECK:       SU([[D]]): GLOBAL_LOAD_LDS_DWORD {{.*}} :: (load (s32) from %ir.g + 8, align 1, addrspace 1), (store (s2048) into %ir.e + 8, align 1, addrspace 3)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    ExitSU: Ord Latency=79 Artificial
; CHECK-NEXT:    SU([[R:[0-9]+]]): Ord Latency=1 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[R]]): {{.*}} = DS_READ_B32_gfx9 {{.*}} :: (load (s32) from %ir.d, addrspace 3)
  %g.gep.1 = getelementptr i32, ptr addrspace(1) %g, i64 1
  store i32 %v, ptr addrspace(1) %h
  %l = load i32, ptr addrspace(1) %g
  store i32 %v, ptr addrspace(3) %d
  store i32 %v, ptr addrspace(1) %g.gep.1
  store i32 %v, ptr %f
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %g, ptr addrspace(3) %e, i32 4, i32 8, i32 0)
  %r = load i32, ptr addrspace(3) %d
  %s = add i32 %l, %r
  ret i32 %s
}

define i32 @lds_promotion_retains_private_store(ptr addrspace(1) %g, ptr addrspace(3) %d, ptr addrspace(5) noalias %a, i32 %v) {
; CHECK-LABEL: lds_promotion_retains_private_store:%bb.0
; CHECK:       Promoting SU([[S:[0-9]+]]) to sequencing store
; CHECK:       Promoting SU([[D:[0-9]+]]) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU({{[0-9]+}}): {{.*}} = SCRATCH_LOAD_DWORD {{.*}} :: (load (s32) from %ir.a, addrspace 5)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data
; CHECK-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[D]]): GLOBAL_LOAD_LDS_DWORD {{.*}} :: (load (s32) from %ir.g, align 1, addrspace 1), (store (s2048) into %ir.d, align 1, addrspace 3)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    ExitSU: Ord Latency=79 Artificial
; CHECK-NOT:     Ord
; CHECK:       SU([[S]]): SCRATCH_STORE_DWORD {{.*}} :: (store (s32) into %ir.a, addrspace 5)
  %l = load i32, ptr addrspace(5) %a
  call void @llvm.amdgcn.global.load.lds(ptr addrspace(1) %g, ptr addrspace(3) %d, i32 4, i32 0, i32 0)
  store i32 %v, ptr addrspace(5) %a
  ret i32 %l
}

define void @flat_promotion_orders_private_store(ptr %f, ptr addrspace(5) noalias %a, i32 %v) {
; CHECK-LABEL: flat_promotion_orders_private_store:%bb.0
; CHECK:       Promoting SU([[S:[0-9]+]]) to sequencing store
; CHECK:       Promoting SU([[F:[0-9]+]]) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU([[F]]): FLAT_STORE_DWORD {{.*}} :: (store (s32) into %ir.f)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[S]]): SCRATCH_STORE_DWORD {{.*}} :: (store (s32) into %ir.a, addrspace 5)
  store i32 %v, ptr %f
  store i32 %v, ptr addrspace(5) %a
  ret void
}

define i32 @flat_source_lds_dma_unordered_with_loads(ptr %f, ptr addrspace(1) %g, ptr addrspace(3) %d, ptr addrspace(5) noalias %a) {
; CHECK-LABEL: flat_source_lds_dma_unordered_with_loads:%bb.0
; CHECK:       Promoting SU([[D:[0-9]+]]) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU({{[0-9]+}}): {{.*}} = GLOBAL_LOAD_DWORD {{.*}} :: (load (s32) from %ir.g, addrspace 1)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data
; CHECK-NOT:     Ord
; CHECK:       SU([[D]]): GLOBAL_LOAD_LDS_DWORD {{.*}} :: (load (s32) from %ir.f, align 1), (store (s2048) into %ir.d, align 1, addrspace 3)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    ExitSU: Ord Latency=79 Artificial
; CHECK-NOT:     Ord
; CHECK:       SU({{[0-9]+}}): {{.*}} = SCRATCH_LOAD_DWORD {{.*}} :: (load (s32) from %ir.a, addrspace 5)
  %l = load i32, ptr addrspace(1) %g
  call void @llvm.amdgcn.load.to.lds.p0(ptr %f, ptr addrspace(3) %d, i32 4, i32 0, i32 0)
  %r = load i32, ptr addrspace(5) %a
  %s = add i32 %l, %r
  ret i32 %s
}

define i32 @private_promotion_prunes_flat_store_to_stack(ptr addrspace(5) noalias %a, ptr addrspace(5) %p, i32 %v) {
; CHECK-LABEL: private_promotion_prunes_flat_store_to_stack:%bb.0
; CHECK:       Promoting SU([[F:[0-9]+]]) to sequencing store
; CHECK:       Promoting SU([[S:[0-9]+]]) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU({{[0-9]+}}): {{.*}} = FLAT_LOAD_DWORD {{.*}} :: (load (s32) from %ir.a.flat)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data
; CHECK-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[S]]): SCRATCH_STORE_DWORD {{.*}} :: (store (s32) into %ir.p, addrspace 5)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[F]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[F]]): FLAT_STORE_DWORD {{.*}} :: (store (s32) into %ir.a.flat)
  %a.flat = addrspacecast ptr addrspace(5) %a to ptr
  %l = load i32, ptr %a.flat
  store i32 %v, ptr addrspace(5) %p
  store i32 %v, ptr %a.flat
  ret i32 %l
}

define void @lds_store_with_two_mmos_promotes_once(ptr addrspace(3) %d, ptr addrspace(3) %e, i32 %v) {
; CHECK-LABEL: lds_store_with_two_mmos_promotes_once:%bb.0
; CHECK:       Promoting SU([[W:[0-9]+]]) to sequencing store
; CHECK:       Promoting SU([[S:[0-9]+]]) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU([[S]]): DS_WRITE_B32_gfx9 {{.*}} :: (store (s32) into %ir.d, addrspace 3)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU([[W]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[W]]): DS_WRITE2_B32_gfx9 {{.*}} :: (store (s32) into %ir.e, addrspace 3), (store (s32) into %ir.e.gep.4, addrspace 3)
  %e.gep.4 = getelementptr i32, ptr addrspace(3) %e, i32 4
  store i32 %v, ptr addrspace(3) %d
  store i32 %v, ptr addrspace(3) %e
  store i32 %v, ptr addrspace(3) %e.gep.4
  ret void
}

define i32 @only_aliasing_loads_ordered_with_private_store(ptr addrspace(3) %d, ptr %f, ptr addrspace(5) %p, ptr addrspace(5) noalias %a, i32 %v) {
; CHECK-LABEL: only_aliasing_loads_ordered_with_private_store:%bb.0
; CHECK:       Promoting SU([[S:[0-9]+]]) to sequencing store
; CHECK-NOT:   Promoting

; CHECK:       SU({{[0-9]+}}): {{.*}} = DS_READ_B32_gfx9 {{.*}} :: (load (s32) from %ir.d, addrspace 3)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data
; CHECK-NOT:     Ord
; CHECK:       SU({{[0-9]+}}): {{.*}} = FLAT_LOAD_DWORD {{.*}} :: (load (s32) from %ir.f)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data
; CHECK-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU({{[0-9]+}}): {{.*}} = SCRATCH_LOAD_DWORD {{.*}} :: (load (s32) from %ir.p, addrspace 5)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data
; CHECK-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU([[S]]): SCRATCH_STORE_DWORD {{.*}} :: (store (s32) into %ir.a, addrspace 5)
  %x = load i32, ptr addrspace(3) %d
  %y = load i32, ptr %f
  %z = load i32, ptr addrspace(5) %p
  store i32 %v, ptr addrspace(5) %a
  %s = add i32 %x, %y
  %t = add i32 %s, %z
  ret i32 %t
}
