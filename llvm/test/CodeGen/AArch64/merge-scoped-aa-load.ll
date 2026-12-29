; RUN: llc < %s -mtriple=aarch64 -mattr=+sve -aarch64-sve-vector-bits-min=256 -stop-after=finalize-isel | FileCheck %s

; Check the AA metadata of a load that is merged from two consecutive loads.

; CHECK-DAG: ![[DOMAIN:[0-9]+]] = distinct !{!{{[0-9]+}}, i1 false, !"domain"}
; CHECK-DAG: ![[SCOPE0:[0-9]+]] = distinct !{!{{[0-9]+}}, ![[DOMAIN]], !"scope 0"}
; CHECK-DAG: ![[SCOPE1:[0-9]+]] = distinct !{!{{[0-9]+}}, ![[DOMAIN]], !"scope 1"}
; CHECK-DAG: ![[SCOPE2:[0-9]+]] = distinct !{!{{[0-9]+}}, ![[DOMAIN]], !"scope 2"}
; CHECK-DAG: ![[SCOPE3:[0-9]+]] = distinct !{!{{[0-9]+}}, ![[DOMAIN]], !"scope 3"}
; CHECK-DAG: ![[NOALIAS:[0-9]+]] = !{![[SCOPE2]]}

; The merged load is in the scopes of both loads. It only keeps the noalias
; scopes that both loads have.
; CHECK-LABEL: name: merge_loads_alias_scopes_and_noalias
; CHECK: - '![[SCOPES:[0-9]+]] = !{![[SCOPE1]], ![[SCOPE0]]}'
; CHECK: (load (s256) from %ir.a, align 16, !alias.scope ![[SCOPES]], !noalias ![[NOALIAS]])
define void @merge_loads_alias_scopes_and_noalias(ptr %a, ptr %b) {
  %gep = getelementptr i8, ptr %a, i64 16
  %l0 = load <4 x i32>, ptr %a, !alias.scope !4, !noalias !5
  %l1 = load <4 x i32>, ptr %gep, !alias.scope !6, !noalias !7
  %shuf = shufflevector <4 x i32> %l0, <4 x i32> %l1, <8 x i32> <i32 1, i32 2, i32 3, i32 4, i32 3, i32 4, i32 5, i32 6>
  store <8 x i32> %shuf, ptr %b
  ret void
}

; Both loads are in scope 1, the first one is also in scope 0 and the second
; one in scope 2. The loads are still merged, and the merged load is in all
; three scopes.
; CHECK-LABEL: name: merge_loads_alias_scopes_partially_intersect
; CHECK: - '![[SCOPES:[0-9]+]] = !{![[SCOPE1]], ![[SCOPE2]], ![[SCOPE0]]}'
; CHECK: (load (s256) from %ir.a, align 16, !alias.scope ![[SCOPES]])
define void @merge_loads_alias_scopes_partially_intersect(ptr %a, ptr %b) {
  %gep = getelementptr i8, ptr %a, i64 16
  %l0 = load <4 x i32>, ptr %a, !alias.scope !12
  %l1 = load <4 x i32>, ptr %gep, !alias.scope !5
  %shuf = shufflevector <4 x i32> %l0, <4 x i32> %l1, <8 x i32> <i32 1, i32 2, i32 3, i32 4, i32 3, i32 4, i32 5, i32 6>
  store <8 x i32> %shuf, ptr %b
  ret void
}

; The first load is in scopes 0 and 1, and only scope 1 is a noalias scope of
; the second load. The loads are still merged. The merged load is in the scopes
; of both loads and only keeps the noalias scope that both loads have.
; CHECK-LABEL: name: merge_loads_alias_scopes_partially_intersect_noalias
; CHECK: - '![[SCOPES:[0-9]+]] = !{![[SCOPE3]], ![[SCOPE0]], ![[SCOPE1]]}'
; CHECK: (load (s256) from %ir.a, align 16, !alias.scope ![[SCOPES]], !noalias ![[NOALIAS]])
define void @merge_loads_alias_scopes_partially_intersect_noalias(ptr %a, ptr %b) {
  %gep = getelementptr i8, ptr %a, i64 16
  %l0 = load <4 x i32>, ptr %a, !alias.scope !12, !noalias !7
  %l1 = load <4 x i32>, ptr %gep, !alias.scope !13, !noalias !5
  %shuf = shufflevector <4 x i32> %l0, <4 x i32> %l1, <8 x i32> <i32 1, i32 2, i32 3, i32 4, i32 3, i32 4, i32 5, i32 6>
  store <8 x i32> %shuf, ptr %b
  ret void
}

; The merged load has no TBAA tag, even if both loads have the same one.
; CHECK-LABEL: name: merge_loads_tbaa
; CHECK: (load (s256) from %ir.a, align 16)
define void @merge_loads_tbaa(ptr %a, ptr %b) {
  %gep = getelementptr i8, ptr %a, i64 16
  %l0 = load <4 x i32>, ptr %a, !tbaa !8
  %l1 = load <4 x i32>, ptr %gep, !tbaa !8
  %shuf = shufflevector <4 x i32> %l0, <4 x i32> %l1, <8 x i32> <i32 1, i32 2, i32 3, i32 4, i32 3, i32 4, i32 5, i32 6>
  store <8 x i32> %shuf, ptr %b
  ret void
}

; Only the first load has AA metadata, so the merged load has none.
; CHECK-LABEL: name: merge_loads_alias_info_on_first_load_only
; CHECK: (load (s256) from %ir.a, align 16)
define void @merge_loads_alias_info_on_first_load_only(ptr %a, ptr %b) {
  %gep = getelementptr i8, ptr %a, i64 16
  %l0 = load <4 x i32>, ptr %a, !tbaa !8, !alias.scope !4, !noalias !5
  %l1 = load <4 x i32>, ptr %gep
  %shuf = shufflevector <4 x i32> %l0, <4 x i32> %l1, <8 x i32> <i32 1, i32 2, i32 3, i32 4, i32 3, i32 4, i32 5, i32 6>
  store <8 x i32> %shuf, ptr %b
  ret void
}

!0 = distinct !{!0, i1 false, !"domain"}
!1 = distinct !{!1, !0, !"scope 0"}
!2 = distinct !{!2, !0, !"scope 1"}
!3 = distinct !{!3, !0, !"scope 2"}
!4 = !{!1}
!5 = !{!2, !3}
!6 = !{!2}
!7 = !{!3}
!8 = !{!9, !9, i64 0}
!9 = !{!"int", !10}
!10 = !{!"tbaa root"}
!11 = distinct !{!11, !0, !"scope 3"}
!12 = !{!1, !2}
!13 = !{!11}
