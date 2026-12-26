;RUN: opt -mtriple='arm64-' %s -S -passes='module(coro-early),cgscc(coro-split,simplifycfg)' -o - | FileCheck %s

; The #dbg_declare_value describes the value of the variable. After coro-split,
; an alloca holds that value, so a #dbg_declare is used with the address.

; CHECK-LABEL: define swifttailcc void @coroutineA
; CHECK-SAME:    (ptr swiftasync %[[frame_ptr:.*]],
; CHECK:  %.debug = alloca double, align 8
; CHECK-NEXT:    #dbg_declare(ptr %.debug, !{{[0-9]+}}, !DIExpression(), !{{[0-9]+}})
; CHECK-NEXT:  store double %0, ptr %.debug, align 8
; CHECK:       %[[frame_ptr_alloca:.*]] = alloca ptr,
; CHECK-NEXT:  #dbg_declare(ptr %[[frame_ptr_alloca]], !{{[0-9]+}}, !DIExpression(DW_OP_deref, DW_OP_plus_uconst, 24), !{{[0-9]+}})
; CHECK-NEXT:  store ptr %[[frame_ptr]], ptr %[[frame_ptr_alloca]]

; ModuleID = '/Users/srastogi/Development/llvm-project-2/llvm/test/Transforms/Coroutines/declare-value.ll'
source_filename = "/Users/srastogi/Development/llvm-project-2/llvm/test/Transforms/Coroutines/declare-value.ll"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-unknown"

@coroutineATu = global <{ i32, i32 }> <{ i32 trunc (i64 sub (i64 ptrtoint (ptr @coroutineA to i64), i64 ptrtoint (ptr @coroutineATu to i64)) to i32), i32 16 }>, align 8

; Function Attrs: presplitcoroutine
define swifttailcc void @coroutineA(ptr swiftasync %arg, double %0) #0 !dbg !1 {
  %var_with_dbg_value = alloca ptr, align 8
  %var_with_dbg_declare = alloca ptr, align 8
    #dbg_declare(ptr %var_with_dbg_declare, !5, !DIExpression(), !7)
    #dbg_declare_value(double %0, !5, !DIExpression(), !7)
  %i2 = call token @llvm.coro.id.async(i32 16, i32 16, i32 0, ptr nonnull @coroutineATu)
  %i3 = call ptr @llvm.coro.begin(token %i2, ptr null)
  %i7 = call ptr @llvm.coro.async.resume(), !dbg !7
  %i10 = call { ptr } (i32, ptr, ptr, ...) @llvm.coro.suspend.async.sl_p0s(i32 0, ptr %i7, ptr nonnull @__swift_async_resume_get_context, ptr nonnull @coroutineA.1, ptr %i7, i64 0, i64 0, ptr %arg), !dbg !7
  call void @dont_optimize(ptr %var_with_dbg_value, ptr %var_with_dbg_declare), !dbg !7
  unreachable, !dbg !7
}

define weak_odr hidden ptr @__swift_async_resume_get_context(ptr %arg) !dbg !8 {
  ret ptr %arg, !dbg !9
}

define hidden swifttailcc void @coroutineA.1(ptr %arg, i64 %arg1, i64 %arg2, ptr %arg3) !dbg !10 {
  ret void, !dbg !11
}

; #dbg_declare_value(X, deref) is equivalent to #dbg_declare(X), and coro-split
; turns the former into the latter.
; Both %in_memory and %pointer are described this way:
;  - %in_memory is an alloca, which is moved into the frame.
;  - %pointer is an SSA value (a call result), which is stored into a frame
;    slot as a pointer, so it needs an extra DW_OP_deref.

; CHECK-LABEL: define swifttailcc void @coroutine_address(
; CHECK:         #dbg_declare(ptr %arg.debug, ![[POINTER:[0-9]+]], !DIExpression(DW_OP_deref, DW_OP_plus_uconst, 32, DW_OP_deref), !
; CHECK-NEXT:    #dbg_declare(ptr %arg.debug, ![[ADDRESS:[0-9]+]], !DIExpression(DW_OP_deref, DW_OP_plus_uconst, 24), !
; CHECK-NEXT:    #dbg_declare(ptr %arg.debug, ![[IN_MEMORY:[0-9]+]], !DIExpression(DW_OP_deref, DW_OP_plus_uconst, 16), !
; CHECK:         #dbg_declare(ptr %pointer, ![[POINTER]], !DIExpression(), !
; CHECK-LABEL: define internal swifttailcc void @coroutine_addressTY0_(
; CHECK:         #dbg_declare(ptr %0, ![[POINTER1:[0-9]+]], !DIExpression(DW_OP_LLVM_entry_value, 1, DW_OP_plus_uconst, 32, DW_OP_deref), !
; CHECK-NEXT:    #dbg_declare(ptr %0, ![[ADDRESS1:[0-9]+]], !DIExpression(DW_OP_LLVM_entry_value, 1, DW_OP_plus_uconst, 24), !
; CHECK-NEXT:    #dbg_declare(ptr %0, ![[IN_MEMORY1:[0-9]+]], !DIExpression(DW_OP_LLVM_entry_value, 1, DW_OP_plus_uconst, 16), !
@coroutine_addressTu = global <{ i32, i32 }> <{ i32 trunc (i64 sub (i64 ptrtoint (ptr @coroutine_address to i64), i64 ptrtoint (ptr @coroutine_addressTu to i64)) to i32), i32 16 }>, align 8

define swifttailcc void @coroutine_address(ptr swiftasync %arg) #0 !dbg !14 {
  %in_memory = alloca ptr, align 8
  %address = alloca ptr, align 8
    #dbg_declare_value(ptr %in_memory, !15, !DIExpression(DW_OP_deref), !16)
    #dbg_declare(ptr %address, !17, !DIExpression(), !16)
  %i2 = call token @llvm.coro.id.async(i32 16, i32 16, i32 0, ptr nonnull @coroutine_addressTu)
  %i3 = call ptr @llvm.coro.begin(token %i2, ptr null)
  %pointer = call ptr @make_pointer(), !dbg !16
    #dbg_declare_value(ptr %pointer, !18, !DIExpression(DW_OP_deref), !16)
  %i7 = call ptr @llvm.coro.async.resume(), !dbg !16
  %i10 = call { ptr } (i32, ptr, ptr, ...) @llvm.coro.suspend.async.sl_p0s(i32 0, ptr %i7, ptr nonnull @__swift_async_resume_get_context, ptr nonnull @coroutineA.1, ptr %i7, i64 0, i64 0, ptr %arg), !dbg !16
  call void @dont_optimize(ptr %in_memory, ptr %address), !dbg !16
  call void @dont_optimize(ptr %pointer, ptr %pointer), !dbg !16
  unreachable, !dbg !16
}

declare ptr @make_pointer()

; #dbg_declare_value records on arguments must be rewritten correctly.

; CHECK-LABEL: define swifttailcc void @coroutine_args(
; CHECK-SAME: ptr swiftasync %ctx, ptr %c, i64 %n, ptr %ind, ptr %field)
; CHECK-DAG: #dbg_declare(ptr %c.debug, ![[CVAR:[0-9]+]], !DIExpression(), !
; CHECK-DAG: store ptr %c, ptr %c.debug
; CHECK-DAG: #dbg_declare(ptr %n.debug, ![[NVAR:[0-9]+]], !DIExpression(), !
; CHECK-DAG: store i64 %n, ptr %n.debug
; CHECK-DAG: #dbg_declare(ptr %ind.debug, ![[INDVAR:[0-9]+]], !DIExpression(DW_OP_deref), !
; CHECK-DAG: store ptr %ind, ptr %ind.debug
; CHECK-DAG: #dbg_declare(ptr %field.debug, ![[FIELDVAR:[0-9]+]], !DIExpression(DW_OP_deref, DW_OP_plus_uconst, 8), !
; CHECK-DAG: store ptr %field, ptr %field.debug
; CHECK-LABEL: define {{.*}} void @coroutine_argsTY0_(
; CHECK-DAG: #dbg_declare(ptr %0, ![[CVAR1:[0-9]+]], !DIExpression(DW_OP_LLVM_entry_value, 1, DW_OP_plus_uconst, 16), !
; CHECK-DAG: #dbg_declare(ptr %0, ![[NVAR1:[0-9]+]], !DIExpression(DW_OP_LLVM_entry_value, 1, DW_OP_plus_uconst, 24), !
; CHECK-DAG: #dbg_declare(ptr %0, ![[INDVAR1:[0-9]+]], !DIExpression(DW_OP_LLVM_entry_value, 1, DW_OP_plus_uconst, 32, DW_OP_deref), !
; CHECK-DAG: #dbg_declare(ptr %0, ![[FIELDVAR1:[0-9]+]], !DIExpression(DW_OP_LLVM_entry_value, 1, DW_OP_plus_uconst, 40, DW_OP_deref, DW_OP_plus_uconst, 8), !
@coroutine_argsTu = global <{ i32, i32 }> <{ i32 trunc (i64 sub (i64 ptrtoint (ptr @coroutine_args to i64), i64 ptrtoint (ptr @coroutine_argsTu to i64)) to i32), i32 16 }>, align 8

define swifttailcc void @coroutine_args(ptr swiftasync %ctx, ptr %c, i64 %n, ptr %ind, ptr %field) #0 !dbg !19 {
entry:
    #dbg_declare_value(ptr %c, !20, !DIExpression(), !23)
    #dbg_declare_value(i64 %n, !21, !DIExpression(), !23)
    #dbg_declare_value(ptr %ind, !22, !DIExpression(DW_OP_deref), !23)
    #dbg_declare_value(ptr %field, !27, !DIExpression(DW_OP_plus_uconst, 8, DW_OP_deref), !23)
  %id = call token @llvm.coro.id.async(i32 16, i32 16, i32 0, ptr nonnull @coroutine_argsTu)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  %resume = call ptr @llvm.coro.async.resume(), !dbg !23
  %s = call { ptr } (i32, ptr, ptr, ...) @llvm.coro.suspend.async.sl_p0s(i32 0, ptr %resume, ptr nonnull @__swift_async_resume_get_context, ptr nonnull @coroutine_args.1, ptr %resume, ptr %ctx), !dbg !23
  call void @use(ptr %c, i64 %n, ptr %ind, ptr %field), !dbg !23
  call void (ptr, i1, ...) @llvm.coro.end.async(ptr %hdl, i1 false), !dbg !23
  unreachable, !dbg !23
}

define hidden swifttailcc void @coroutine_args.1(ptr %fn, ptr %ctx) !dbg !25 {
  musttail call swifttailcc void @g(ptr swiftasync %ctx), !dbg !26
  ret void, !dbg !26
}

; A #dbg_declare_value that does not end in DW_OP_deref and is not spilled
; to the frame is converted to a #dbg_value.

; CHECK-LABEL: define swifttailcc void @coroutine_value(
; CHECK:         %[[VALUE:.*]] = call i64 @make_int()
; CHECK-NEXT:    #dbg_value(i64 %[[VALUE]], ![[VALUEVAR:[0-9]+]], !DIExpression(), !
; CHECK-NEXT:    call void @use_int(i64 %[[VALUE]])
@coroutine_valueTu = global <{ i32, i32 }> <{ i32 trunc (i64 sub (i64 ptrtoint (ptr @coroutine_value to i64), i64 ptrtoint (ptr @coroutine_valueTu to i64)) to i32), i32 16 }>, align 8

define swifttailcc void @coroutine_value(ptr swiftasync %ctx) #0 !dbg !28 {
entry:
  %id = call token @llvm.coro.id.async(i32 16, i32 16, i32 0, ptr nonnull @coroutine_valueTu)
  %hdl = call ptr @llvm.coro.begin(token %id, ptr null)
  %value = call i64 @make_int(), !dbg !30
    #dbg_declare_value(i64 %value, !29, !DIExpression(), !30)
  call void @use_int(i64 %value), !dbg !30
  %resume = call ptr @llvm.coro.async.resume(), !dbg !30
  %s = call { ptr } (i32, ptr, ptr, ...) @llvm.coro.suspend.async.sl_p0s(i32 0, ptr %resume, ptr nonnull @__swift_async_resume_get_context, ptr nonnull @coroutine_args.1, ptr %resume, ptr %ctx), !dbg !30
  call void (ptr, i1, ...) @llvm.coro.end.async(ptr %hdl, i1 false), !dbg !30
  unreachable, !dbg !30
}

declare i64 @make_int()
declare void @use_int(i64)

declare swifttailcc void @g(ptr swiftasync)
declare void @use(ptr, i64, ptr, ptr)
declare void @llvm.coro.end.async(ptr, i1, ...)

declare void @dont_optimize(ptr, ptr)

; Function Attrs: nomerge nounwind
declare ptr @llvm.coro.async.resume() #1

; Function Attrs: nounwind
declare ptr @llvm.coro.begin(token, ptr writeonly) #2

; Function Attrs: nounwind
declare token @llvm.coro.id.async(i32, i32, i32, ptr) #2

; Function Attrs: nomerge nounwind
declare { ptr } @llvm.coro.suspend.async.sl_p0s(i32, ptr, ptr, ...) #1

attributes #0 = { presplitcoroutine }
attributes #1 = { nomerge nounwind }
attributes #2 = { nounwind }

!12 = !{null}
!13 = !DISubroutineType(types: !12)
!llvm.module.flags = !{!0}


; CHECK-DAG: ![[POINTER]] = !DILocalVariable(name: "pointer"
; CHECK-DAG: ![[ADDRESS]] = !DILocalVariable(name: "address"
; CHECK-DAG: ![[IN_MEMORY]] = !DILocalVariable(name: "in_memory"

; CHECK-DAG: ![[POINTER1]] = !DILocalVariable(name: "pointer"
; CHECK-DAG: ![[ADDRESS1]] = !DILocalVariable(name: "address"
; CHECK-DAG: ![[IN_MEMORY1]] = !DILocalVariable(name: "in_memory"

; CHECK-DAG: ![[CVAR]] = !DILocalVariable(name: "c"
; CHECK-DAG: ![[NVAR]] = !DILocalVariable(name: "n"
; CHECK-DAG: ![[INDVAR]] = !DILocalVariable(name: "ind"
; CHECK-DAG: ![[FIELDVAR]] = !DILocalVariable(name: "field"

; CHECK-DAG: ![[CVAR1]] = !DILocalVariable(name: "c"
; CHECK-DAG: ![[NVAR1]] = !DILocalVariable(name: "n"
; CHECK-DAG: ![[INDVAR1]] = !DILocalVariable(name: "ind"
; CHECK-DAG: ![[FIELDVAR1]] = !DILocalVariable(name: "field"

; CHECK-DAG: ![[VALUEVAR]] = !DILocalVariable(name: "value"

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !DISubprogram(scope: null, spFlags: DISPFlagDefinition, type: !13, unit: !2, retainedNodes: !4)
!2 = distinct !DICompileUnit(language: DW_LANG_Swift, file: !3, isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!3 = !DIFile(filename: "blah", directory: "")
!4 = !{}
!5 = !DILocalVariable(scope: !1, type: !6)
!6 = distinct !DICompositeType(tag: DW_TAG_structure_type, name: "Klass")
!7 = !DILocation(line: 0, scope: !1)
!8 = distinct !DISubprogram(scope: null, spFlags: DISPFlagDefinition, type: !13, unit: !2)
!9 = !DILocation(line: 0, scope: !8)
!10 = distinct !DISubprogram(scope: null, spFlags: DISPFlagDefinition, type: !13, unit: !2)
!11 = !DILocation(line: 0, scope: !10)
!14 = distinct !DISubprogram(scope: null, spFlags: DISPFlagDefinition, type: !13, unit: !2, retainedNodes: !4)
!15 = !DILocalVariable(name: "in_memory", scope: !14, type: !6)
!16 = !DILocation(line: 0, scope: !14)
!17 = !DILocalVariable(name: "address", scope: !14, type: !6)
!18 = !DILocalVariable(name: "pointer", scope: !14, type: !6)
!19 = distinct !DISubprogram(name: "coroutine_args", scope: null, spFlags: DISPFlagDefinition | DISPFlagOptimized, type: !13, unit: !2, retainedNodes: !4)
!20 = !DILocalVariable(name: "c", arg: 1, scope: !19, type: !24)
!21 = !DILocalVariable(name: "n", arg: 2, scope: !19, type: !24)
!22 = !DILocalVariable(name: "ind", arg: 3, scope: !19, type: !24)
!23 = !DILocation(line: 1, scope: !19)
!24 = !DIBasicType(name: "Int", size: 64, encoding: DW_ATE_signed)
!25 = distinct !DISubprogram(scope: null, spFlags: DISPFlagDefinition, type: !13, unit: !2)
!26 = !DILocation(line: 0, scope: !25)
!27 = !DILocalVariable(name: "field", arg: 4, scope: !19, type: !24)
!28 = distinct !DISubprogram(name: "coroutine_value", scope: null, spFlags: DISPFlagDefinition | DISPFlagOptimized, type: !13, unit: !2, retainedNodes: !4)
!29 = !DILocalVariable(name: "value", scope: !28, type: !24)
!30 = !DILocation(line: 1, scope: !28)
