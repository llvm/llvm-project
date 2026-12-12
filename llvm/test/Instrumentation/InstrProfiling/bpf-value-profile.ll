;; Value profiling is implemented as calls into the profiling runtime, which BPF
;; does not have. The value sites are erased, so the data record must not
;; advertise any, nor record the function address that only value profiling
;; consumes, and neither value counters nor vtable records are emitted.

; RUN: opt < %s -mtriple=bpfel-unknown-unknown -passes=instrprof \
; RUN:   -enable-vtable-value-profiling -S | FileCheck %s

; CHECK-NOT: __profvp_
; CHECK-NOT: __profvt_
; CHECK: @__profd_foo = private global {{.*}}, ptr null, ptr null, i32 1, [3 x i16] zeroinitializer, i16 0, i32 0 }
; CHECK-NOT: __profvp_
; CHECK-NOT: __profvt_
; CHECK-NOT: __llvm_prf_vnds
; CHECK-NOT: __llvm_profile_instrument_target

@__profn_foo = private constant [3 x i8] c"foo"
@vtable = constant [1 x ptr] [ptr @foo], !type !8

define i32 @foo(ptr %f) !dbg !4 {
  call void @llvm.instrprof.increment(ptr @__profn_foo, i64 12884901887, i32 1, i32 0)
  %1 = ptrtoint ptr %f to i64
  call void @llvm.instrprof.value.profile(ptr @__profn_foo, i64 12884901887, i64 %1, i32 0, i32 0)
  %2 = tail call i32 %f()
  ret i32 %2
}

declare void @llvm.instrprof.increment(ptr, i64, i32, i32)
declare void @llvm.instrprof.value.profile(ptr, i64, i64, i32, i32)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3, !7}

!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "clang", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug, globals: !2)
!1 = !DIFile(filename: "t.bpf.c", directory: "/")
!2 = !{}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "foo", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !6)
!6 = !{null}
!7 = !{i32 1, !"EnableValueProfiling", i32 1}
!8 = !{i64 0, !"vtable"}
