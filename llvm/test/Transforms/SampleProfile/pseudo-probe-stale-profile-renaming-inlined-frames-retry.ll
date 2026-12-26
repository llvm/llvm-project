; REQUIRES: x86_64-linux
; REQUIRES: asserts
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/pseudo-probe-stale-profile-renaming-inlined-frames-retry.prof --salvage-stale-profile --salvage-unused-profile -S --debug-only=sample-profile-matcher --min-call-count-for-cg-matching=0 --min-func-count-for-cg-matching=0 -o /dev/null 2>&1 | FileCheck %s

;; The renamed b::Y (_ZN1b1YEv, a::Y in the profile) and b::X (_ZN1b1XEv) have
;; no function left, only inlined code: b::Y is inlined into F1, which has no
;; profile, and into b::X, which is inlined into main. b::Y's frame is first
;; (both have the inline depth 1, and F1 comes first) but has no profile under
;; its name. Only the matching of b::X's frame matches b::Y to the unused
;; profile of a::Y, so the frames without a profile are retried, and the
;; matching runs for b::Y with the profile of a::Y.

; CHECK: Run stale profile matching for _ZN1b1XEv
; CHECK-NEXT: Inlined callee _ZN1b1YEv matches profile:_ZN1a1YEv [basename: Y]
; CHECK-NEXT: Run stale profile matching for _ZN1b1YEv

;; Generated from:
;; volatile int x;
;; __attribute__((noinline)) int bar(int v) { return v + 1; }
;; namespace b {
;; __attribute__((always_inline)) inline void Y() { x = bar(x); }
;; __attribute__((always_inline)) inline void X() { x += 2; Y(); }
;; } // namespace b
;; void F1() { b::Y(); }
;; int main() {
;;   for (int i = 0; i < 10; ++i)
;;     b::X();
;;   return 0;
;; }

source_filename = "t.cpp"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@x = dso_local global i32 0, align 4, !dbg !0

define dso_local noundef range(i32 -2147483647, -2147483648) i32 @_Z3bari(i32 noundef %v) local_unnamed_addr #0 !dbg !25 {
entry:
    #dbg_value(i32 %v, !29, !DIExpression(), !30)
  call void @llvm.pseudoprobe(i64 3727899762981752933, i64 1, i32 0, i64 -1), !dbg !31
  %add = add nsw i32 %v, 1, !dbg !32
  ret i32 %add, !dbg !33
}

define dso_local void @_Z2F1v() local_unnamed_addr #1 !dbg !34 {
entry:
  call void @llvm.pseudoprobe(i64 2274162235331834166, i64 1, i32 0, i64 -1), !dbg !37
  call void @llvm.pseudoprobe(i64 3259345206003093133, i64 1, i32 0, i64 -1), !dbg !38
  %0 = load volatile i32, ptr @x, align 4, !dbg !38, !tbaa !43
  %call.i = tail call noundef i32 @_Z3bari(i32 noundef %0), !dbg !44
  store volatile i32 %call.i, ptr @x, align 4, !dbg !46, !tbaa !43
  ret void, !dbg !47
}

define dso_local noundef i32 @main() local_unnamed_addr #1 !dbg !48 {
entry:
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 1, i32 0, i64 -1), !dbg !54
    #dbg_value(i32 0, !52, !DIExpression(), !55)
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 2, i32 0, i64 -1), !dbg !56
  br label %for.body, !dbg !58

for.cond.cleanup:                                 ; preds = %for.body
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 3, i32 0, i64 -1), !dbg !59
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 7, i32 0, i64 -1), !dbg !60
  ret i32 0, !dbg !60

for.body:                                         ; preds = %entry, %for.body
  %i.02 = phi i32 [ 0, %entry ], [ %inc, %for.body ]
    #dbg_value(i32 %i.02, !52, !DIExpression(), !55)
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 4, i32 0, i64 -1), !dbg !61
  call void @llvm.pseudoprobe(i64 3721537937461236216, i64 1, i32 0, i64 -1), !dbg !62
  %0 = load volatile i32, ptr @x, align 4, !dbg !62, !tbaa !43
  %add.i = add nsw i32 %0, 2, !dbg !66
  store volatile i32 %add.i, ptr @x, align 4, !dbg !67, !tbaa !43
  call void @llvm.pseudoprobe(i64 3259345206003093133, i64 1, i32 0, i64 -1), !dbg !68
  %1 = load volatile i32, ptr @x, align 4, !dbg !68, !tbaa !43
  %call.i.i = tail call noundef i32 @_Z3bari(i32 noundef %1), !dbg !71
  store volatile i32 %call.i.i, ptr @x, align 4, !dbg !72, !tbaa !43
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 6, i32 0, i64 -1), !dbg !73
  %inc = add nuw nsw i32 %i.02, 1, !dbg !74
    #dbg_value(i32 %inc, !52, !DIExpression(), !55)
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 2, i32 0, i64 -1), !dbg !56
  %exitcond.not = icmp eq i32 %inc, 10, !dbg !75
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !dbg !76, !llvm.loop !77
}

declare void @llvm.pseudoprobe(i64 immarg, i64 immarg, i32 immarg, i64 immarg) #2

attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" "use-sample-profile" }
attributes #1 = { mustprogress nofree norecurse nosync nounwind memory(readwrite, argmem: none, target_mem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" "use-sample-profile" }
attributes #2 = { mustprogress nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: readwrite) }

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!7, !8, !9, !10, !11, !12, !13}
!llvm.ident = !{!14}
!llvm.errno.tbaa = !{!15}
!llvm.pseudo_probe_desc = !{!20, !21, !22, !23, !24}

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !3, line: 1, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !3, producer: "clang version 24.0.0", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, globals: !4, splitDebugInlining: false, nameTableKind: None)
!3 = !DIFile(filename: "t.cpp", directory: ".", checksumkind: CSK_MD5, checksum: "f858ecfc684fd43f8f11d255758f75ec")
!4 = !{!0}
!5 = !DIDerivedType(tag: DW_TAG_volatile_type, baseType: !6)
!6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!7 = !{i32 7, !"Dwarf Version", i32 5}
!8 = !{i32 2, !"Debug Info Version", i32 3}
!9 = !{i32 2, !"debugger-tuning", !"gdb"}
!10 = !{i32 8, !"PIC Level", i32 2}
!11 = !{i32 7, !"PIE Level", i32 2}
!12 = !{i32 7, !"uwtable", i32 2}
!13 = !{i32 7, !"debug-info-assignment-tracking", i1 true}
!14 = !{!"clang version 24.0.0"}
!15 = !{!16, !17, i64 0}
!16 = !{!"__libc_errno", !17, i64 0}
!17 = !{!"int", !18, i64 0}
!18 = !{!"omnipotent char", !19, i64 0}
!19 = !{!"Simple C++ TBAA"}
!20 = !{i64 3727899762981752933, i64 4294967295, !"_Z3bari"}
!21 = !{i64 2274162235331834166, i64 281479271677951, !"_Z2F1v"}
!22 = !{i64 3259345206003093133, i64 281479271677951, !"_ZN1b1YEv"}
!23 = !{i64 -2624081020897602054, i64 281582264815352, !"main"}
!24 = !{i64 3721537937461236216, i64 281479271677951, !"_ZN1b1XEv"}
!25 = distinct !DISubprogram(name: "bar", linkageName: "_Z3bari", scope: !3, file: !3, line: 2, type: !26, scopeLine: 2, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2, retainedNodes: !28, keyInstructions: true)
!26 = !DISubroutineType(types: !27)
!27 = !{!6, !6}
!28 = !{!29}
!29 = !DILocalVariable(name: "v", arg: 1, scope: !25, file: !3, line: 2, type: !6)
!30 = !DILocation(line: 0, scope: !25)
!31 = !DILocation(line: 2, column: 51, scope: !25)
!32 = !DILocation(line: 2, column: 53, scope: !25, atomGroup: 1, atomRank: 2)
!33 = !DILocation(line: 2, column: 44, scope: !25, atomGroup: 1, atomRank: 1)
!34 = distinct !DISubprogram(name: "F1", linkageName: "_Z2F1v", scope: !3, file: !3, line: 7, type: !35, scopeLine: 7, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2, keyInstructions: true)
!35 = !DISubroutineType(types: !36)
!36 = !{null}
!37 = !DILocation(line: 7, column: 13, scope: !34)
!38 = distinct !DILocation(line: 4, column: 58, scope: !39, inlinedAt: !41)
!39 = distinct !DISubprogram(name: "Y", linkageName: "_ZN1b1YEv", scope: !40, file: !3, line: 4, type: !35, scopeLine: 4, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2, keyInstructions: true)
!40 = !DINamespace(name: "b", scope: null)
!41 = distinct !DILocation(line: 7, column: 13, scope: !42)
!42 = !DILexicalBlockFile(scope: !34, file: !3, discriminator: 455082007)
!43 = !{!17, !17, i64 0}
!44 = distinct !DILocation(line: 4, column: 54, scope: !45, inlinedAt: !41, atomGroup: 1, atomRank: 2)
!45 = !DILexicalBlockFile(scope: !39, file: !3, discriminator: 455082007)
!46 = distinct !DILocation(line: 4, column: 52, scope: !39, inlinedAt: !41, atomGroup: 1, atomRank: 1)
!47 = !DILocation(line: 7, column: 21, scope: !34, atomGroup: 1, atomRank: 1)
!48 = distinct !DISubprogram(name: "main", scope: !3, file: !3, line: 8, type: !49, scopeLine: 8, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2, retainedNodes: !51, keyInstructions: true)
!49 = !DISubroutineType(types: !50)
!50 = !{!6}
!51 = !{!52}
!52 = !DILocalVariable(name: "i", scope: !53, file: !3, line: 9, type: !6)
!53 = distinct !DILexicalBlock(scope: !48, file: !3, line: 9, column: 3)
!54 = !DILocation(line: 9, column: 12, scope: !53, atomGroup: 1, atomRank: 1)
!55 = !DILocation(line: 0, scope: !53)
!56 = !DILocation(line: 9, column: 19, scope: !57)
!57 = distinct !DILexicalBlock(scope: !53, file: !3, line: 9, column: 3)
!58 = !DILocation(line: 9, column: 3, scope: !53, atomGroup: 8, atomRank: 1)
!59 = !DILocation(line: 0, scope: !48)
!60 = !DILocation(line: 11, column: 3, scope: !48, atomGroup: 6, atomRank: 1)
!61 = !DILocation(line: 10, column: 5, scope: !57)
!62 = distinct !DILocation(line: 5, column: 52, scope: !63, inlinedAt: !64)
!63 = distinct !DISubprogram(name: "X", linkageName: "_ZN1b1XEv", scope: !40, file: !3, line: 5, type: !35, scopeLine: 5, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2, keyInstructions: true)
!64 = distinct !DILocation(line: 10, column: 5, scope: !65)
!65 = !DILexicalBlockFile(scope: !57, file: !3, discriminator: 455082031)
!66 = distinct !DILocation(line: 5, column: 52, scope: !63, inlinedAt: !64, atomGroup: 1, atomRank: 2)
!67 = distinct !DILocation(line: 5, column: 52, scope: !63, inlinedAt: !64, atomGroup: 1, atomRank: 1)
!68 = distinct !DILocation(line: 4, column: 58, scope: !39, inlinedAt: !69)
!69 = distinct !DILocation(line: 5, column: 58, scope: !70, inlinedAt: !64)
!70 = !DILexicalBlockFile(scope: !63, file: !3, discriminator: 455082007)
!71 = distinct !DILocation(line: 4, column: 54, scope: !45, inlinedAt: !69, atomGroup: 1, atomRank: 2)
!72 = distinct !DILocation(line: 4, column: 52, scope: !39, inlinedAt: !69, atomGroup: 1, atomRank: 1)
!73 = !DILocation(line: 9, column: 27, scope: !57)
!74 = !DILocation(line: 9, column: 27, scope: !57, atomGroup: 4, atomRank: 2)
!75 = !DILocation(line: 9, column: 21, scope: !57, atomGroup: 2, atomRank: 1)
!76 = !DILocation(line: 9, column: 3, scope: !53, atomGroup: 3, atomRank: 1)
!77 = distinct !{!77, !78, !79, !80, !81}
!78 = !DILocation(line: 9, column: 3, scope: !53)
!79 = !DILocation(line: 10, column: 10, scope: !53)
!80 = !{!"llvm.loop.mustprogress"}
!81 = !{!"llvm.loop.unroll.disable"}
