; REQUIRES: asserts
; RUN: llc < %s -mtriple=arm64-apple-ios -debug-only=machine-scheduler \
; RUN:   -store-sequencing-max-frontier-size=3 \
; RUN:   -store-sequencing=true 2>&1 | FileCheck %s --check-prefixes=CHECK,FRONTIER

; RUN: llc < %s -mtriple=arm64-apple-ios -debug-only=machine-scheduler \
; RUN:   -store-sequencing-max-memops-in-flight=5 \
; RUN:   -store-sequencing=true 2>&1 | FileCheck %s --check-prefixes=CHECK,INFLIGHT

; RUN: llc < %s -mtriple=arm64-apple-ios -debug-only=machine-scheduler \
; RUN:   -store-sequencing-max-load-ordering-stores=3 \
; RUN:   -store-sequencing=true 2>&1 | FileCheck %s --check-prefixes=CHECK,LOADORDER

; RUN: llc < %s -mtriple=arm64-apple-ios -debug-only=machine-scheduler \
; RUN:   -store-sequencing-max-frontier-size=3 \
; RUN:   -store-sequencing-max-memops-in-flight=5 \
; RUN:   -store-sequencing-max-load-ordering-stores=3 \
; RUN:   -store-sequencing=true 2>&1 | FileCheck %s --check-prefixes=CHECK,ALL

define void @test_oversize_unanalyzable_frontier_results_in_promotion(ptr %p) {
; CHECK-LABEL: test_oversize_unanalyzable_frontier_results_in_promotion:%bb.0

; FRONTIER:       Promoting SU([[S0:[0-9]+]]) to sequencing store
; FRONTIER:       Promoting SU([[S1:[0-9]+]]) to sequencing store
; FRONTIER:       SU([[S1]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.10)
; FRONTIER-NOT:   {{^}}SU(
; FRONTIER:       Successors:
; FRONTIER-NEXT:    SU([[S0]]): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; FRONTIER:       SU([[S0]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.50)

; INFLIGHT:       Promoting SU([[S:[0-9]+]]) to sequencing store
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT:       SU([[B]]): STRWui {{.*}} :: (store (s32) into %ir.p)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; INFLIGHT:       SU([[S]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.50)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  store i32 5, ptr %p.gep.50
  ret void
}

define i32 @test_noalias_unanalyzable_load_not_retained_across_promotion(ptr %p) {
; CHECK-LABEL: test_noalias_unanalyzable_load_not_retained_across_promotion:%bb.0

; FRONTIER:       Promoting SU([[S0:[0-9]+]]) to sequencing store
; FRONTIER:       Promoting SU([[S1:[0-9]+]]) to sequencing store
; FRONTIER:       SU([[S1]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.20)
; FRONTIER-NOT:   {{^}}SU(
; FRONTIER:       Successors:
; FRONTIER-NEXT:    SU([[S0]]): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU([[L:[0-9]+]]): Ord Latency=1 Barrier
; FRONTIER:       SU([[L]]): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p.gep.60)
; FRONTIER:       SU([[S0]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.50)

; INFLIGHT:       Promoting SU([[S0:[0-9]+]]) to sequencing store
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT:       Promoting SU([[S1:[0-9]+]]) to sequencing store
; INFLIGHT:       SU([[S1]]): STRWui {{.*}} :: (store (s32) into %ir.p)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU([[B]]): Ord Latency=0 Barrier
; INFLIGHT:       SU([[B]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.10)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU([[L:[0-9]+]]): Ord Latency=1 Barrier
; INFLIGHT-NEXT:    SU([[S0]]): Ord Latency=0 Barrier
; INFLIGHT:       SU([[L]]): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p.gep.60)
; INFLIGHT:       SU([[S0]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.50)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %p.gep.60 = getelementptr i32, ptr %p, i64 60

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  %x = load i32, ptr %p.gep.60
  store i32 5, ptr %p.gep.50

  ret i32 %x
}

define i32 @test_dropped_load_ordering_stores_order_load_before_sequencing_store(ptr %p, ptr %q) {
; CHECK-LABEL: test_dropped_load_ordering_stores_order_load_before_sequencing_store:%bb.0

; LOADORDER:       Promoting SU({{[0-9]+}}) to sequencing store
; LOADORDER:       Promoting SU({{[0-9]+}}) to sequencing store
; LOADORDER:       Promoting SU({{[0-9]+}}) to sequencing store
; LOADORDER:       Promoting SU({{[0-9]+}}) to sequencing store
; LOADORDER:       Promoting SU([[S:[0-9]+]]) to sequencing store
; LOADORDER-NOT:   Promoting
; LOADORDER:       SU({{[0-9]+}}): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p.gep.20)
; LOADORDER-NOT:   {{^}}SU(
; LOADORDER:       Successors:
; LOADORDER-NEXT:    SU({{[0-9]+}}): Data Latency=2 Reg=%{{[0-9]+}}
; LOADORDER-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; LOADORDER:       SU([[S]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.10)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %q.gep.1 = getelementptr i32, ptr %q, i64 1
  %q.gep.2 = getelementptr i32, ptr %q, i64 2
  %q.gep.3 = getelementptr i32, ptr %q, i64 3

  %x = load i32, ptr %p.gep.20
  store i32 1, ptr %p.gep.10
  %a = load i32, ptr %q
  store i32 2, ptr %p.gep.20
  %b = load i32, ptr %q.gep.1
  store i32 3, ptr %p.gep.30
  %c = load i32, ptr %q.gep.2
  store i32 4, ptr %p.gep.40
  %d = load i32, ptr %q.gep.3
  store i32 5, ptr %p.gep.50
  %s.0 = add i32 %x, %a
  %s.1 = add i32 %s.0, %b
  %s.2 = add i32 %s.1, %c
  %s.3 = add i32 %s.2, %d
  ret i32 %s.3
}

define i32 @test_frontier_size_limit_keeps_load_ordering_stores(ptr %p) {
; CHECK-LABEL: test_frontier_size_limit_keeps_load_ordering_stores:%bb.0

; FRONTIER:       Promoting SU({{[0-9]+}}) to sequencing store
; FRONTIER:       Promoting SU([[S:[0-9]+]]) to sequencing store
; FRONTIER:       SU({{[0-9]+}}): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p.gep.20)
; FRONTIER-NOT:   {{^}}SU(
; FRONTIER:       Successors:
; FRONTIER-NEXT:    SU({{[0-9]+}}): Data Latency=2 Reg=%{{[0-9]+}}
; FRONTIER-NEXT:    SU([[T:[0-9]+]]): Ord Latency=0 Memory
; FRONTIER-NOT:     Ord
; FRONTIER:       SU([[S]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.10)
; FRONTIER:       SU([[T]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.20)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50

  %x = load i32, ptr %p.gep.20
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  store i32 5, ptr %p.gep.50
  ret i32 %x
}

define i32 @test_load_ordering_stores_at_limit_queried_precisely(ptr %p, ptr %q) {
; CHECK-LABEL: test_load_ordering_stores_at_limit_queried_precisely:%bb.0

; LOADORDER:       Promoting SU({{[0-9]+}}) to sequencing store
; LOADORDER:       Promoting SU({{[0-9]+}}) to sequencing store
; LOADORDER:       Promoting SU({{[0-9]+}}) to sequencing store
; LOADORDER:       Promoting SU([[S:[0-9]+]]) to sequencing store
; LOADORDER-NOT:   Promoting
; LOADORDER:       SU({{[0-9]+}}): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p.gep.20)
; LOADORDER-NOT:   {{^}}SU(
; LOADORDER:       Successors:
; LOADORDER-NEXT:    SU({{[0-9]+}}): Data Latency=2 Reg=%{{[0-9]+}}
; LOADORDER-NEXT:    SU([[T:[0-9]+]]): Ord Latency=0 Memory
; LOADORDER-NOT:     Ord
; LOADORDER:       SU([[S]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.10)
; LOADORDER:       SU([[T]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.20)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %q.gep.1 = getelementptr i32, ptr %q, i64 1
  %q.gep.2 = getelementptr i32, ptr %q, i64 2

  %x = load i32, ptr %p.gep.20
  store i32 1, ptr %p.gep.10
  %a = load i32, ptr %q
  store i32 2, ptr %p.gep.20
  %b = load i32, ptr %q.gep.1
  store i32 3, ptr %p.gep.30
  %c = load i32, ptr %q.gep.2
  store i32 4, ptr %p.gep.40
  %s.0 = add i32 %x, %a
  %s.1 = add i32 %s.0, %b
  %s.2 = add i32 %s.1, %c
  ret i32 %s.2
}

define void @test_oversize_analyzable_frontier_results_in_promotion(ptr noalias %p) {
; CHECK-LABEL: test_oversize_analyzable_frontier_results_in_promotion:%bb.0

; FRONTIER:       Promoting SU([[S:[0-9]+]]) to sequencing store
; FRONTIER:       SU([[S]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.20)
; FRONTIER-NOT:   {{^}}SU(
; FRONTIER:       Successors:
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; FRONTIER-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier

; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT:       SU([[B]]): STRWui {{.*}} :: (store (s32) into %ir.p)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  store i32 5, ptr %p.gep.50
  ret void
}

define void @test_excess_memops_in_flight_introduce_barrier(ptr noalias %p, ptr noalias %q, ptr noalias %r, ptr noalias %s, ptr noalias %t, ptr %u) {
; CHECK-LABEL: test_excess_memops_in_flight_introduce_barrier:%bb.0
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT:       SU([[B]]): STRWui {{.*}} :: (store (s32) into %ir.u)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
  store i32 0, ptr %u ; unanalyzable
  store i32 1, ptr %p
  store i32 2, ptr %q
  store i32 3, ptr %r
  store i32 4, ptr %s
  store i32 5, ptr %t
  ret void
}

define void @test_excess_memops_in_flight_introduce_barrier_repeatedly(ptr noalias %p) {
; CHECK-LABEL: test_excess_memops_in_flight_introduce_barrier_repeatedly:%bb.0
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B0:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT-NOT:   Number of in-flight
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B1:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT-NOT:   Number of in-flight
; INFLIGHT:       SU([[B1]]): STRWui {{.*}} :: (store (s32) into %ir.p)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU([[B0]]): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT:       SU([[B0]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.60)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %p.gep.60 = getelementptr i32, ptr %p, i64 60
  %p.gep.70 = getelementptr i32, ptr %p, i64 70
  %p.gep.80 = getelementptr i32, ptr %p, i64 80
  %p.gep.90 = getelementptr i32, ptr %p, i64 90
  %p.gep.100 = getelementptr i32, ptr %p, i64 100
  %p.gep.110 = getelementptr i32, ptr %p, i64 110

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  store i32 5, ptr %p.gep.50
  store i32 6, ptr %p.gep.60
  store i32 7, ptr %p.gep.70
  store i32 8, ptr %p.gep.80
  store i32 9, ptr %p.gep.90
  store i32 10, ptr %p.gep.100
  store i32 11, ptr %p.gep.110
  ret void
}

define void @test_promotion_discounts_memops_in_flight(ptr %p) {
; CHECK-LABEL: test_promotion_discounts_memops_in_flight:%bb.0

; INFLIGHT:       Promoting SU([[S0:[0-9]+]]) to sequencing store
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT:       Promoting SU([[S1:[0-9]+]]) to sequencing store
; INFLIGHT:       SU([[S1]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.20)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU([[B]]): Ord Latency=0 Barrier
; INFLIGHT:       SU([[B]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.30)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU([[S0]]): Ord Latency=0 Barrier
; INFLIGHT:       SU([[S0]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.80)

; ALL-NOT:   Number of in-flight
; ALL:       Promoting SU([[S0:[0-9]+]]) to sequencing store
; ALL-NOT:   Number of in-flight
; ALL:       Promoting SU([[S1:[0-9]+]]) to sequencing store
; ALL-NOT:   Number of in-flight
; ALL:       Promoting SU([[S2:[0-9]+]]) to sequencing store
; ALL-NOT:   {{Promoting|Number of in-flight}}
; ALL:       SU([[S2]]): STRWui {{.*}} :: (store (s32) into %ir.p)
; ALL-NOT:   {{^}}SU(
; ALL:       Successors:
; ALL-NEXT:    SU([[S1]]): Ord Latency=0 Barrier
; ALL-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; ALL-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; ALL-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; ALL:       SU([[S1]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.40)
; ALL-NOT:   {{^}}SU(
; ALL:       Successors:
; ALL-NEXT:    SU([[S0]]): Ord Latency=0 Barrier
; ALL-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; ALL-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; ALL-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; ALL:       SU([[S0]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.80)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %p.gep.60 = getelementptr i32, ptr %p, i64 60
  %p.gep.70 = getelementptr i32, ptr %p, i64 70
  %p.gep.80 = getelementptr i32, ptr %p, i64 80

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  store i32 5, ptr %p.gep.50
  store i32 6, ptr %p.gep.60
  store i32 7, ptr %p.gep.70
  store i32 8, ptr %p.gep.80
  ret void
}

define i32 @test_retained_loads_count_towards_memops_in_flight(ptr %p, i64 %i) {
; CHECK-LABEL: test_retained_loads_count_towards_memops_in_flight:%bb.0
; INFLIGHT:       Promoting SU([[S:[0-9]+]]) to sequencing store
; INFLIGHT-NOT:   Number of in-flight
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT:       SU([[B]]): STRWui {{.*}} :: (store (s32) into %ir.p)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=0 Barrier
; INFLIGHT-NEXT:    SU([[L:[0-9]+]]): Ord Latency=1 Barrier
; INFLIGHT-NEXT:    SU([[S]]): Ord Latency=0 Barrier
; INFLIGHT:       SU([[S]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.40)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU({{[0-9]+}}): Ord Latency=1 Memory
; INFLIGHT:       SU([[L]]): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p.gep.50)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %p.gep.i = getelementptr i32, ptr %p, i64 %i

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  %x = load i32, ptr %p.gep.50
  %y = load i32, ptr %p.gep.i
  %z = add i32 %x, %y
  ret i32 %z
}

define void @test_load_ordering_stores_count_towards_memops_in_flight(ptr %p, ptr %q, ptr %r, ptr %s, ptr %t, ptr %u) {
; CHECK-LABEL: test_load_ordering_stores_count_towards_memops_in_flight:%bb.0
; INFLIGHT:       Number of in-flight memory operations reached 5, promoting SU([[B:[0-9]+]]) to barrier chain and clearing maps.
; INFLIGHT:       SU([[B]]): STRWui {{.*}} :: (store (s32) into %ir.p)

; ALL-NOT:       Number of in-flight
  store i32 0, ptr %p
  store i32 1, ptr %q
  store i32 2, ptr %r
  store i32 3, ptr %s
  store i32 4, ptr %t
  store i32 5, ptr %u
  ret void
}

define void @test_promotion_after_drop_discounts_memops_in_flight(ptr %p) {
; CHECK-LABEL: test_promotion_after_drop_discounts_memops_in_flight:%bb.0

; ALL-NOT:   Number of in-flight
; ALL:       Promoting SU({{[0-9]+}}) to sequencing store
; ALL-NOT:   Number of in-flight
; ALL:       Promoting SU({{[0-9]+}}) to sequencing store
; ALL-NOT:   Number of in-flight
; ALL:       Promoting SU({{[0-9]+}}) to sequencing store
; ALL-NOT:   Number of in-flight
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %p.gep.60 = getelementptr i32, ptr %p, i64 60
  %p.gep.70 = getelementptr i32, ptr %p, i64 70
  %p.gep.80 = getelementptr i32, ptr %p, i64 80
  %p.gep.90 = getelementptr i32, ptr %p, i64 90

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store i32 4, ptr %p.gep.40
  store i32 5, ptr %p.gep.50
  store i32 6, ptr %p.gep.60
  store i32 7, ptr %p.gep.70
  store i32 8, ptr %p.gep.80
  store i32 9, ptr %p.gep.90
  ret void
}

define void @test_memops_in_flight_reset_after_barrier(ptr %p) {
; CHECK-LABEL: test_memops_in_flight_reset_after_barrier:%bb.0
; INFLIGHT-NOT:   Number of in-flight
; INFLIGHT:       Promoting SU([[S0:[0-9]+]]) to sequencing store
; INFLIGHT-NOT:   Number of in-flight
; INFLIGHT:       Global memory object and new barrier chain: SU([[V:[0-9]+]]).
; INFLIGHT-NOT:   Number of in-flight
; INFLIGHT:       Promoting SU([[S1:[0-9]+]]) to sequencing store
; INFLIGHT-NOT:   Number of in-flight
; INFLIGHT:       SU([[S1]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.30)
; INFLIGHT-NOT:   {{^}}SU(
; INFLIGHT:       Successors:
; INFLIGHT-NEXT:    SU([[V]]): Ord Latency=0 Barrier
; INFLIGHT:       SU([[V]]): STRWui {{.*}} :: (volatile store (s32) into %ir.p.gep.40)
; INFLIGHT:       SU([[S0]]): STRWui {{.*}} :: (store (s32) into %ir.p.gep.80)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %p.gep.60 = getelementptr i32, ptr %p, i64 60
  %p.gep.70 = getelementptr i32, ptr %p, i64 70
  %p.gep.80 = getelementptr i32, ptr %p, i64 80

  store i32 0, ptr %p
  store i32 1, ptr %p.gep.10
  store i32 2, ptr %p.gep.20
  store i32 3, ptr %p.gep.30
  store volatile i32 4, ptr %p.gep.40
  store i32 5, ptr %p.gep.50
  store i32 6, ptr %p.gep.60
  store i32 7, ptr %p.gep.70
  store i32 8, ptr %p.gep.80
  ret void
}

define i32 @test_barrier_clears_load_ordering_stores(ptr %p, ptr %q, ptr %r, ptr %s, ptr %t) {
; CHECK-LABEL: test_barrier_clears_load_ordering_stores:%bb.0
; CHECK:       Global memory object and new barrier chain: SU([[V:[0-9]+]]).
; CHECK-NOT:   Number of in-flight
; CHECK:       SU({{[0-9]+}}): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data Latency=2 Reg=%{{[0-9]+}}
; CHECK-NEXT:    SU([[V]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU({{[0-9]+}}): STRWui {{.*}} :: (store (s32) into %ir.p.gep.2)
  %p.gep.2 = getelementptr i32, ptr %p, i64 2

  store i32 0, ptr %t
  store i32 1, ptr %s
  %x = load i32, ptr %p
  store i32 3, ptr %p.gep.2
  store volatile i32 4, ptr %r
  store i32 5, ptr %q
  store i32 6, ptr %p
  ret i32 %x
}

define i32 @test_barrier_resets_dropped_load_ordering_stores(ptr %p, ptr %q) {
; CHECK-LABEL: test_barrier_resets_dropped_load_ordering_stores:%bb.0
; CHECK:       Global memory object and new barrier chain: SU([[V:[0-9]+]]).
; CHECK:       SU({{[0-9]+}}): {{.*}} = LDRWui {{.*}} :: (load (s32) from %ir.p)
; CHECK-NOT:   {{^}}SU(
; CHECK:       Successors:
; CHECK-NEXT:    SU({{[0-9]+}}): Data Latency=2 Reg=%{{[0-9]+}}
; CHECK-NEXT:    SU([[V]]): Ord Latency=0 Barrier
; CHECK-NOT:     Ord
; CHECK:       SU({{[0-9]+}}): STRWui {{.*}} :: (store (s32) into %ir.p.gep.60)
  %p.gep.10 = getelementptr i32, ptr %p, i64 10
  %p.gep.20 = getelementptr i32, ptr %p, i64 20
  %p.gep.30 = getelementptr i32, ptr %p, i64 30
  %p.gep.40 = getelementptr i32, ptr %p, i64 40
  %p.gep.50 = getelementptr i32, ptr %p, i64 50
  %p.gep.60 = getelementptr i32, ptr %p, i64 60

  %x = load i32, ptr %p
  store i32 0, ptr %p.gep.60
  store volatile i32 1, ptr %q
  store i32 2, ptr %p.gep.10
  store i32 3, ptr %p.gep.20
  store i32 4, ptr %p.gep.30
  store i32 5, ptr %p.gep.40
  store i32 6, ptr %p.gep.50
  ret i32 %x
}
