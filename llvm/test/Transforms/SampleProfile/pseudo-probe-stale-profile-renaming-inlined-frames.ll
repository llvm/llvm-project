; REQUIRES: x86_64-linux
; REQUIRES: asserts
; RUN: opt < %s -passes=sample-profile -sample-profile-file=%S/Inputs/pseudo-probe-stale-profile-renaming-inlined-frames.prof --salvage-stale-profile --salvage-unused-profile -report-profile-staleness -S --debug-only=sample-profile-matcher -pass-remarks=inline --min-call-count-for-cg-matching=0 --min-func-count-for-cg-matching=0 --func-profile-similarity-threshold=70 2>&1 | FileCheck %s

;; baz and the renamed b::foo (_ZN1b3fooEv, a::foo in the profile) have no
;; function left, only inlined code in main and test_noninline (as in a ThinLTO
;; post-link backend after the pre-link inlining). The renamed b::block_only
;; (_ZN1b10block_onlyEv, a::block_only in the profile) is called only from the
;; inlined baz. The matching runs for the inlined-only functions with the IR
;; anchors of their inlined code, so baz's callsite is matched to the unused
;; profile of a::block_only, and the loader inlines b::block_only to match the
;; profile's contexts.

; CHECK: Inlined callee _ZN1b3fooEv matches profile:_ZN1a3fooEv [basename: foo]
; CHECK: Run stale profile matching for _ZN1b3fooEv
; CHECK: Run stale profile matching for baz
; CHECK: Function:_ZN1b10block_onlyEv matches profile:_ZN1a10block_onlyEv
; CHECK: (1/3) of functions' profile are matched and (55/81) of samples are reused by call graph matching.
; CHECK: (2/2) of callsites and (54/55) of samples are recovered by stale profile matching.
; CHECK: '_ZN1b10block_onlyEv' inlined into 'main' to match profiling context {{.*}} at callsite baz:1:3.2 @ _ZN1b3fooEv:2:3.3 @ main:2:7.5;
; CHECK: '_ZN1b10block_onlyEv' inlined into 'main' to match profiling context {{.*}} at callsite baz:1:3.2 @ main:3:7.6;

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@x = dso_local global i32 0, align 4, !dbg !0

; Function Attrs: noinline nounwind uwtable
define dso_local i32 @bar(i32 noundef %x) #0 !dbg !22 {
entry:
    #dbg_value(i32 %x, !26, !DIExpression(), !27)
  call void @llvm.pseudoprobe(i64 -2012135647395072713, i64 1, i32 0, i64 -1), !dbg !28
  %add = add nsw i32 %x, 1, !dbg !29
  ret i32 %add, !dbg !30
}

; Function Attrs: nounwind uwtable
define dso_local void @_ZN1b10block_onlyEv() #1 !dbg !31 {
entry:
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 1, i32 0, i64 -1), !dbg !34
  %0 = load volatile i32, ptr @x, align 4, !dbg !34, !tbaa !36
  %cmp = icmp eq i32 %0, 9999, !dbg !40
  br i1 %cmp, label %if.then, label %if.else, !dbg !41

if.then:                                          ; preds = %entry
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 2, i32 0, i64 -1), !dbg !42
  %1 = load volatile i32, ptr @x, align 4, !dbg !42, !tbaa !36
  %add = add nsw i32 %1, 1000, !dbg !42
  store volatile i32 %add, ptr @x, align 4, !dbg !42, !tbaa !36
  br label %if.end10, !dbg !43

if.else:                                          ; preds = %entry
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 3, i32 0, i64 -1), !dbg !44
  %2 = load volatile i32, ptr @x, align 4, !dbg !44, !tbaa !36
  %cmp1 = icmp eq i32 %2, 999, !dbg !46
  br i1 %cmp1, label %if.then2, label %if.else4, !dbg !47

if.then2:                                         ; preds = %if.else
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 4, i32 0, i64 -1), !dbg !48
  %3 = load volatile i32, ptr @x, align 4, !dbg !48, !tbaa !36
  %add3 = add nsw i32 %3, 100, !dbg !48
  store volatile i32 %add3, ptr @x, align 4, !dbg !48, !tbaa !36
  br label %if.end10, !dbg !49

if.else4:                                         ; preds = %if.else
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 5, i32 0, i64 -1), !dbg !50
  %4 = load volatile i32, ptr @x, align 4, !dbg !50, !tbaa !36
  %cmp5 = icmp eq i32 %4, 99, !dbg !52
  br i1 %cmp5, label %if.then6, label %if.else8, !dbg !53

if.then6:                                         ; preds = %if.else4
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 6, i32 0, i64 -1), !dbg !54
  %5 = load volatile i32, ptr @x, align 4, !dbg !54, !tbaa !36
  %add7 = add nsw i32 %5, 10, !dbg !54
  store volatile i32 %add7, ptr @x, align 4, !dbg !54, !tbaa !36
  br label %if.end10, !dbg !55

if.else8:                                         ; preds = %if.else4
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 7, i32 0, i64 -1), !dbg !56
  %6 = load volatile i32, ptr @x, align 4, !dbg !56, !tbaa !36
  %inc = add nsw i32 %6, 1, !dbg !56
  store volatile i32 %inc, ptr @x, align 4, !dbg !56, !tbaa !36
  br label %if.end10

if.end10:                                         ; preds = %if.else8, %if.then6, %if.then2, %if.then
  call void @llvm.pseudoprobe(i64 2964250471062803127, i64 10, i32 0, i64 -1), !dbg !57
  ret void, !dbg !57
}

; Function Attrs: noinline nounwind uwtable
define dso_local void @test_noninline() #0 !dbg !58 {
entry:
  call void @llvm.pseudoprobe(i64 -5610330892148506720, i64 1, i32 0, i64 -1), !dbg !59
  call void @llvm.pseudoprobe(i64 5381804724291869009, i64 1, i32 0, i64 -1), !dbg !60
  %0 = load volatile i32, ptr @x, align 4, !dbg !60, !tbaa !36
  %call.i = call i32 @bar(i32 noundef %0), !dbg !64
  %1 = load volatile i32, ptr @x, align 4, !dbg !66, !tbaa !36
  %add.i = add nsw i32 %1, %call.i, !dbg !66
  store volatile i32 %add.i, ptr @x, align 4, !dbg !66, !tbaa !36
  call void @llvm.pseudoprobe(i64 7546896869197086323, i64 1, i32 0, i64 -1), !dbg !67
  call void @_ZN1b10block_onlyEv(), !dbg !71
  %2 = load volatile i32, ptr @x, align 4, !dbg !73, !tbaa !36
  %call1.i = call i32 @bar(i32 noundef %2), !dbg !74
  %3 = load volatile i32, ptr @x, align 4, !dbg !76, !tbaa !36
  %add2.i = add nsw i32 %3, %call1.i, !dbg !76
  store volatile i32 %add2.i, ptr @x, align 4, !dbg !76, !tbaa !36
  ret void, !dbg !77
}

; Function Attrs: nounwind uwtable
define dso_local void @cold_func() #1 !dbg !78 {
entry:
  call void @llvm.pseudoprobe(i64 2711072140522378707, i64 1, i32 0, i64 -1), !dbg !79
  ret void, !dbg !80
}

; Function Attrs: nounwind uwtable
define dso_local i32 @main() #1 !dbg !81 {
entry:
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 1, i32 0, i64 -1), !dbg !87
    #dbg_value(i32 0, !85, !DIExpression(), !88)
  br label %for.cond, !dbg !89

for.cond:                                         ; preds = %for.body, %entry
  %i.0 = phi i32 [ 0, %entry ], [ %inc, %for.body ], !dbg !90
    #dbg_value(i32 %i.0, !85, !DIExpression(), !88)
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 2, i32 0, i64 -1), !dbg !91
  %cmp = icmp slt i32 %i.0, 1000000, !dbg !93
  br i1 %cmp, label %for.body, label %for.cond.cleanup, !dbg !94

for.cond.cleanup:                                 ; preds = %for.cond
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 3, i32 0, i64 -1), !dbg !95
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 9, i32 0, i64 -1), !dbg !96
  call void @cold_func(), !dbg !97
  ret i32 0, !dbg !99

for.body:                                         ; preds = %for.cond
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 4, i32 0, i64 -1), !dbg !100
  call void @llvm.pseudoprobe(i64 5381804724291869009, i64 1, i32 0, i64 -1), !dbg !102
  %0 = load volatile i32, ptr @x, align 4, !dbg !102, !tbaa !36
  %call.i = call i32 @bar(i32 noundef %0), !dbg !105
  %1 = load volatile i32, ptr @x, align 4, !dbg !106, !tbaa !36
  %add.i = add nsw i32 %1, %call.i, !dbg !106
  store volatile i32 %add.i, ptr @x, align 4, !dbg !106, !tbaa !36
  call void @llvm.pseudoprobe(i64 7546896869197086323, i64 1, i32 0, i64 -1), !dbg !107
  call void @_ZN1b10block_onlyEv(), !dbg !109
  %2 = load volatile i32, ptr @x, align 4, !dbg !110, !tbaa !36
  %call1.i = call i32 @bar(i32 noundef %2), !dbg !111
  %3 = load volatile i32, ptr @x, align 4, !dbg !112, !tbaa !36
  %add2.i = add nsw i32 %3, %call1.i, !dbg !112
  store volatile i32 %add2.i, ptr @x, align 4, !dbg !112, !tbaa !36
  call void @llvm.pseudoprobe(i64 7546896869197086323, i64 1, i32 0, i64 -1), !dbg !113
  call void @_ZN1b10block_onlyEv(), !dbg !116
  call void @test_noninline(), !dbg !117
  call void @llvm.pseudoprobe(i64 -2624081020897602054, i64 8, i32 0, i64 -1), !dbg !119
  %inc = add nsw i32 %i.0, 1, !dbg !119
    #dbg_value(i32 %inc, !85, !DIExpression(), !88)
  br label %for.cond, !dbg !120, !llvm.loop !121
}

; Function Attrs: nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: readwrite)
declare void @llvm.pseudoprobe(i64, i64, i32, i64) #2

attributes #0 = { noinline nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" "use-sample-profile" }
attributes #1 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cmov,+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" "use-sample-profile" }
attributes #2 = { nocallback nofree nosync nounwind willreturn memory(inaccessiblemem: readwrite) }

!llvm.dbg.cu = !{!2}
!llvm.module.flags = !{!7, !8, !9, !10, !11, !12, !13}
!llvm.ident = !{!14}
!llvm.pseudo_probe_desc = !{!15, !16, !17, !18, !19, !20, !21}

!0 = !DIGlobalVariableExpression(var: !1, expr: !DIExpression())
!1 = distinct !DIGlobalVariable(name: "x", scope: !2, file: !3, line: 1, type: !5, isLocal: false, isDefinition: true)
!2 = distinct !DICompileUnit(language: DW_LANG_C11, file: !3, producer: "clang version 19.0.0git (https://github.com/llvm/llvm-project.git 2e1509152224d8ffbeac84c489920dcbaeefc2b2)", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug, globals: !4, splitDebugInlining: false, nameTableKind: None)
!3 = !DIFile(filename: "test_rename.c", directory: "/home/wlei/local/toytest/rename", checksumkind: CSK_MD5, checksum: "b07f600b3cdefd40bd44932bc13c33f5")
!4 = !{!0}
!5 = !DIDerivedType(tag: DW_TAG_volatile_type, baseType: !6)
!6 = !DIBasicType(name: "int", size: 32, encoding: DW_ATE_signed)
!7 = !{i32 7, !"Dwarf Version", i32 5}
!8 = !{i32 2, !"Debug Info Version", i32 3}
!9 = !{i32 1, !"wchar_size", i32 4}
!10 = !{i32 8, !"PIC Level", i32 2}
!11 = !{i32 7, !"PIE Level", i32 2}
!12 = !{i32 7, !"uwtable", i32 2}
!13 = !{i32 7, !"debug-info-assignment-tracking", i1 true}
!14 = !{!"clang version 19.0.0git (https://github.com/llvm/llvm-project.git 2e1509152224d8ffbeac84c489920dcbaeefc2b2)"}
!15 = !{i64 -2012135647395072713, i64 4294967295, !"bar"}
!16 = !{i64 2964250471062803127, i64 206551239323, !"new_block_only"}
!17 = !{i64 7546896869197086323, i64 281479271677951, !"baz"}
!18 = !{i64 5381804724291869009, i64 844429225099263, !"new_foo"}
!19 = !{i64 -5610330892148506720, i64 281479271677951, !"test_noninline"}
!20 = !{i64 2711072140522378707, i64 281479271677951, !"cold_func"}
!21 = !{i64 -2624081020897602054, i64 1126003093360596, !"main"}
!22 = distinct !DISubprogram(name: "bar", scope: !3, file: !3, line: 3, type: !23, scopeLine: 3, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2, retainedNodes: !25)
!23 = !DISubroutineType(types: !24)
!24 = !{!6, !6}
!25 = !{!26}
!26 = !DILocalVariable(name: "x", arg: 1, scope: !22, file: !3, line: 3, type: !6)
!27 = !DILocation(line: 0, scope: !22)
!28 = !DILocation(line: 4, column: 10, scope: !22)
!29 = !DILocation(line: 4, column: 12, scope: !22)
!30 = !DILocation(line: 4, column: 3, scope: !22)
!31 = distinct !DISubprogram(name: "block_only", linkageName: "_ZN1b10block_onlyEv", scope: !3, file: !3, line: 7, type: !32, scopeLine: 7, flags: DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2)
!32 = !DISubroutineType(types: !33)
!33 = !{null}
!34 = !DILocation(line: 8, column: 6, scope: !35)
!35 = distinct !DILexicalBlock(scope: !31, file: !3, line: 8, column: 6)
!36 = !{!37, !37, i64 0}
!37 = !{!"int", !38, i64 0}
!38 = !{!"omnipotent char", !39, i64 0}
!39 = !{!"Simple C/C++ TBAA"}
!40 = !DILocation(line: 8, column: 8, scope: !35)
!41 = !DILocation(line: 8, column: 6, scope: !31)
!42 = !DILocation(line: 9, column: 7, scope: !35)
!43 = !DILocation(line: 9, column: 5, scope: !35)
!44 = !DILocation(line: 10, column: 12, scope: !45)
!45 = distinct !DILexicalBlock(scope: !35, file: !3, line: 10, column: 12)
!46 = !DILocation(line: 10, column: 14, scope: !45)
!47 = !DILocation(line: 10, column: 12, scope: !35)
!48 = !DILocation(line: 11, column: 7, scope: !45)
!49 = !DILocation(line: 11, column: 5, scope: !45)
!50 = !DILocation(line: 12, column: 12, scope: !51)
!51 = distinct !DILexicalBlock(scope: !45, file: !3, line: 12, column: 12)
!52 = !DILocation(line: 12, column: 14, scope: !51)
!53 = !DILocation(line: 12, column: 12, scope: !45)
!54 = !DILocation(line: 13, column: 7, scope: !51)
!55 = !DILocation(line: 13, column: 5, scope: !51)
!56 = !DILocation(line: 15, column: 6, scope: !51)
!57 = !DILocation(line: 16, column: 1, scope: !31)
!58 = distinct !DISubprogram(name: "test_noninline", scope: !3, file: !3, line: 28, type: !32, scopeLine: 28, flags: DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2)
!59 = !DILocation(line: 29, column: 3, scope: !58)
!60 = !DILocation(line: 23, column: 12, scope: !61, inlinedAt: !62)
!61 = distinct !DISubprogram(name: "foo", linkageName: "_ZN1b3fooEv", scope: !3, file: !3, line: 22, type: !32, scopeLine: 22, flags: DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2)
!62 = distinct !DILocation(line: 29, column: 3, scope: !63)
!63 = !DILexicalBlockFile(scope: !58, file: !3, discriminator: 186646551)
!64 = !DILocation(line: 23, column: 8, scope: !65, inlinedAt: !62)
!65 = !DILexicalBlockFile(scope: !61, file: !3, discriminator: 186646551)
!66 = !DILocation(line: 23, column: 5, scope: !61, inlinedAt: !62)
!67 = !DILocation(line: 19, column: 3, scope: !68, inlinedAt: !69)
!68 = distinct !DISubprogram(name: "baz", linkageName: "baz", scope: !3, file: !3, line: 18, type: !32, scopeLine: 18, flags: DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2)
!69 = distinct !DILocation(line: 24, column: 3, scope: !70, inlinedAt: !62)
!70 = !DILexicalBlockFile(scope: !61, file: !3, discriminator: 186646559)
!71 = !DILocation(line: 19, column: 3, scope: !72, inlinedAt: !69)
!72 = !DILexicalBlockFile(scope: !68, file: !3, discriminator: 186646551)
!73 = !DILocation(line: 25, column: 12, scope: !61, inlinedAt: !62)
!74 = !DILocation(line: 25, column: 8, scope: !75, inlinedAt: !62)
!75 = !DILexicalBlockFile(scope: !61, file: !3, discriminator: 186646567)
!76 = !DILocation(line: 25, column: 5, scope: !61, inlinedAt: !62)
!77 = !DILocation(line: 30, column: 1, scope: !58)
!78 = distinct !DISubprogram(name: "cold_func", scope: !3, file: !3, line: 32, type: !32, scopeLine: 32, flags: DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2)
!79 = !DILocation(line: 32, column: 20, scope: !78)
!80 = !DILocation(line: 32, column: 37, scope: !78)
!81 = distinct !DISubprogram(name: "main", scope: !3, file: !3, line: 34, type: !82, scopeLine: 34, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !2, retainedNodes: !84)
!82 = !DISubroutineType(types: !83)
!83 = !{!6}
!84 = !{!85}
!85 = !DILocalVariable(name: "i", scope: !86, file: !3, line: 35, type: !6)
!86 = distinct !DILexicalBlock(scope: !81, file: !3, line: 35, column: 3)
!87 = !DILocation(line: 35, column: 12, scope: !86)
!88 = !DILocation(line: 0, scope: !86)
!89 = !DILocation(line: 35, column: 8, scope: !86)
!90 = !DILocation(line: 35, scope: !86)
!91 = !DILocation(line: 35, column: 19, scope: !92)
!92 = distinct !DILexicalBlock(scope: !86, file: !3, line: 35, column: 3)
!93 = !DILocation(line: 35, column: 21, scope: !92)
!94 = !DILocation(line: 35, column: 3, scope: !86)
!95 = !DILocation(line: 0, scope: !81)
!96 = !DILocation(line: 40, column: 3, scope: !81)
!97 = !DILocation(line: 40, column: 3, scope: !98)
!98 = !DILexicalBlockFile(scope: !81, file: !3, discriminator: 186646615)
!99 = !DILocation(line: 41, column: 1, scope: !81)
!100 = !DILocation(line: 36, column: 7, scope: !101)
!101 = distinct !DILexicalBlock(scope: !92, file: !3, line: 35, column: 41)
!102 = !DILocation(line: 23, column: 12, scope: !61, inlinedAt: !103)
!103 = distinct !DILocation(line: 36, column: 7, scope: !104)
!104 = !DILexicalBlockFile(scope: !101, file: !3, discriminator: 186646575)
!105 = !DILocation(line: 23, column: 8, scope: !65, inlinedAt: !103)
!106 = !DILocation(line: 23, column: 5, scope: !61, inlinedAt: !103)
!107 = !DILocation(line: 19, column: 3, scope: !68, inlinedAt: !108)
!108 = distinct !DILocation(line: 24, column: 3, scope: !70, inlinedAt: !103)
!109 = !DILocation(line: 19, column: 3, scope: !72, inlinedAt: !108)
!110 = !DILocation(line: 25, column: 12, scope: !61, inlinedAt: !103)
!111 = !DILocation(line: 25, column: 8, scope: !75, inlinedAt: !103)
!112 = !DILocation(line: 25, column: 5, scope: !61, inlinedAt: !103)
!113 = !DILocation(line: 19, column: 3, scope: !68, inlinedAt: !114)
!114 = distinct !DILocation(line: 37, column: 7, scope: !115)
!115 = !DILexicalBlockFile(scope: !101, file: !3, discriminator: 186646583)
!116 = !DILocation(line: 19, column: 3, scope: !72, inlinedAt: !114)
!117 = !DILocation(line: 38, column: 7, scope: !118)
!118 = !DILexicalBlockFile(scope: !101, file: !3, discriminator: 186646591)
!119 = !DILocation(line: 35, column: 37, scope: !92)
!120 = !DILocation(line: 35, column: 3, scope: !92)
!121 = distinct !{!121, !94, !122, !123}
!122 = !DILocation(line: 39, column: 3, scope: !86)
!123 = !{!"llvm.loop.mustprogress"}
