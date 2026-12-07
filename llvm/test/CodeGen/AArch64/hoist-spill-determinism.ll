; RUN: llc -O2 -mtriple=arm64-apple-macosx13.0.0 -split-threshold-for-reg-with-hint=0 < %s | FileCheck %s
;
; Regression test for non-deterministic codegen in HoistSpillHelper caused by
; iterating pointer-keyed sets/maps (SmallPtrSet<MachineInstr *, 16>, etc.).
; Prior to using deterministic containers, iterating redundant spills in
; different orders caused LiveRangeEdit::eliminateDeadDefs to shrink a shared
; base register in different orders, changing whether a dead ADDXri remained
; under -DLLVM_ENABLE_REVERSE_ITERATION=ON or ASLR.

; CHECK-LABEL: _hoist_spill_determinism:
; CHECK:       bl _grow_one
; CHECK-NEXT:  ldp x13, x11, [sp, #8]
; CHECK-NEXT:  add x10, sp, #168
; CHECK-NEXT:  mov w8, wzr

declare fastcc void @drop_histograms(ptr)
declare fastcc void @predictor_new(ptr, ptr, i64)
declare fastcc void @grow_one() #0
declare fastcc void @tree_read(ptr, ptr, i64, i1, ptr)
declare fastcc void @decode_channel(ptr, ptr, ptr, i64, ptr)

define fastcc i64 @hoist_spill_determinism(ptr %0, ptr %1, i1 %2, ptr %3, i1 %4, i1 %5, i64 %6) {
  %8 = alloca [96 x i8], align 8
  %9 = alloca [39 x i8], align 1
  %10 = alloca [56 x i8], align 8
  %11 = alloca [24 x i8], align 8
  %12 = alloca [56 x i8], align 8
  %13 = alloca [208 x i8], align 8
  %14 = alloca [208 x i8], align 8
  %15 = alloca [80 x i8], align 8
  %16 = alloca [56 x i8], align 8
  %17 = alloca [80 x i8], align 8
  %18 = alloca [24 x i8], align 8
  %19 = alloca [24 x i8], align 8
  %20 = load ptr, ptr %0, align 8
  %21 = load i64, ptr null, align 8
  %22 = getelementptr i8, ptr %14, i64 24
  br label %23
23:
  br i1 %4, label %24, label %27
24:
  %25 = getelementptr i8, ptr %20, i64 %21
  %26 = icmp eq ptr null, %25
  br i1 %26, label %29, label %23
27:
  %28 = load i64, ptr null, align 8
  call void @llvm.lifetime.start.p0(ptr %17)
  call void @llvm.lifetime.start.p0(ptr %16)
  call fastcc void @read_unconditional()
  br i1 %2, label %30, label %32
common.ret:
  %common.ret.op = phi i64 [ 0, %75 ], [ 0, %29 ], [ 0, %32 ], [ 0, %42 ], [ 0, %55 ], [ 0, %48 ]
  ret i64 %common.ret.op
29:
  store i8 0, ptr %0, align 8
  br label %common.ret
30:
  %31 = shl i64 %28, 1
  ret i64 %31
32:
  %33 = getelementptr i8, ptr %17, i64 8
  call void @llvm.memcpy.p0.p0.i64(ptr %33, ptr %16, i64 56, i1 false)
  call void @llvm.lifetime.end.p0(ptr %16)
  call void @llvm.memcpy.p0.p0.i64(ptr %15, ptr null, i64 80, i1 false)
  call void @llvm.lifetime.end.p0(ptr %17)
  %34 = select i1 false, i1 false, i1 false
  br i1 %34, label %common.ret, label %35
35:
  call void @llvm.lifetime.start.p0(ptr %14)
  %36 = trunc i8 0 to i1
  br i1 %36, label %38, label %37
37:
  call void @llvm.lifetime.start.p0(ptr %13)
  call fastcc void @tree_read(ptr %13, ptr null, i64 0, i1 false, ptr null)
  call void @llvm.memcpy.p0.p0.i64(ptr %0, ptr null, i64 144, i1 false)
  call void @llvm.lifetime.end.p0(ptr %13)
  br label %38
38:
  %39 = phi ptr [ %22, %37 ], [ null, %35 ]
  %40 = phi ptr [ null, %37 ], [ %0, %35 ]
  br i1 %4, label %41, label %43
41:
  br i1 %2, label %42, label %.critedge
42:
  call void @llvm.lifetime.start.p0(ptr %11)
  store i64 %28, ptr %11, align 8
  br label %common.ret
43:
  br i1 %2, label %44, label %.critedge
.critedge:
  store i64 0, ptr %0, align 8
  br label %49
44:
  store i64 1, ptr %0, align 8
  %45 = getelementptr i8, ptr %0, i64 8
  store i64 0, ptr %45, align 8
  %46 = getelementptr i8, ptr %0, i64 16
  store i64 0, ptr %46, align 8
  %47 = getelementptr i8, ptr %0, i64 36
  store <2 x i32> zeroinitializer, ptr %47, align 4
  br label %75
48:
  br i1 %2, label %common.ret, label %49
49:
  %50 = lshr i64 1, %6
  %51 = icmp eq i64 %50, 0
  br i1 %51, label %48, label %52
52:
  %53 = load i64, ptr %40, align 8
  %54 = icmp ugt i64 %53, 0
  br i1 %54, label %55, label %56
55:
  store volatile i32 0, ptr null, align 4
  br label %common.ret
56:
  %57 = icmp eq i64 0, 0
  br i1 %57, label %63, label %58
58:
  %59 = phi i1 [ true, %70 ], [ false, %56 ]
  br label %60
60:
  %61 = load i32, ptr %3, align 4
  %62 = load i32, ptr null, align 4
  br i1 %5, label %65, label %66
63:
  %64 = phi i1 [ false, %67 ], [ false, %56 ], [ %71, %70 ]
  br i1 %2, label %72, label %74
65:
  call fastcc void @grow_one()
  store i32 %61, ptr %1, align 4
  store i32 %62, ptr %0, align 4
  br label %70
66:
  br i1 %4, label %67, label %70
67:
  %68 = icmp slt i32 %61, 0
  %69 = select i1 %68, i32 %62, i32 0
  store i32 %69, ptr %0, align 4
  br i1 %2, label %63, label %60
70:
  %71 = phi i1 [ false, %65 ], [ %59, %66 ]
  br i1 %2, label %63, label %58
72:
  %73 = select i1 %64, i32 1, i32 0
  store i32 %73, ptr %0, align 8
  br label %75
74:
  call void @llvm.lifetime.start.p0(ptr %8)
  call fastcc void @predictor_new(ptr null, ptr null, i64 0)
  store i8 0, ptr %0, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr null, ptr %8, i64 96, i1 false)
  call fastcc void @decode_channel(ptr null, ptr null, ptr %20, i64 %21, ptr %39)
  br label %75
75:
  call fastcc void @drop_histograms(ptr %22)
  br label %common.ret
}

declare fastcc void @read_unconditional() #0
attributes #0 = { cold }
