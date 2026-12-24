; RUN: llc -mtriple=bpfel -mcpu=v3 -O2 < %s | FileCheck %s
;
; Reduced from a program of this shape, where %38 is 'pos':
;   if (pos >= 255) return;
;   buf[pos] = '/';
;   pos++;
;   bpf_probe_read_kernel_str(&buf[pos], 256, name);
; The verifier narrows the range of the register that is compared, and older
; verifiers do not narrow the stack slot it was loaded from. If 'pos' lives in
; a stack slot that is loaded once for the comparison and again for the
; access, the access gets the unchecked range and the program is rejected:
;   w1 = *(u32 *)(r10 - 8)
;   if w1 > 254 goto ...
;   w4 = *(u32 *)(r10 - 8)
;   r1 = w4
; Between the check and the helper call, 'pos' must not be loaded again.

; CHECK-LABEL: f:
; CHECK:       if w{{[0-9]+}} > 254 goto
; CHECK-NOT:   = *(u32 *)(r10 -
; CHECK:       call 115

target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"

define i32 @f(i32 %0, i1 %1) {
  store i32 0, ptr null, align 4
  %3 = call ptr inttoptr (i64 1 to ptr)(ptr null, ptr null)
  %4 = call i64 inttoptr (i64 113 to ptr)(ptr null, i32 0, ptr null)
  %5 = load i32, ptr null, align 4
  %6 = call i32 @llvm.usub.sat.i32(i32 %5, i32 251)
  %7 = zext i32 %6 to i64
  %8 = getelementptr i8, ptr null, i64 %7
  store ptr %8, ptr null, align 8
  %9 = call i64 inttoptr (i64 113 to ptr)(ptr null, i32 0, ptr null)
  %10 = load ptr, ptr null, align 8
  %11 = icmp eq ptr null, null
  br i1 %11, label %32, label %12

12:
  %13 = call i32 @llvm.umin.i32(i32 %0, i32 1)
  br label %16

14:
  %15 = add i64 0, 0
  br label %16

16:
  %17 = phi ptr [ %10, %12 ], [ null, %14 ]
  %18 = phi i32 [ %13, %12 ], [ %21, %14 ]
  %19 = phi ptr [ null, %12 ], [ %17, %14 ]
  %20 = phi i64 [ 1, %12 ], [ 0, %14 ]
  %21 = load i32, ptr null, align 4
  %22 = or i32 %18, 1
  %23 = icmp ult i32 %22, 0
  br i1 %23, label %24, label %31

24:
  %25 = load i64, ptr null, align 8
  %26 = getelementptr i8, ptr %19, i64 %25
  %27 = call i64 inttoptr (i64 113 to ptr)(ptr null, i32 1, ptr %26)
  %28 = icmp eq i64 %20, 1
  br i1 %28, label %29, label %14

29:
  %30 = or i1 true, false
  br i1 %30, label %32, label %31

31:
  br label %32

32:
  %33 = phi i32 [ 0, %29 ], [ 1, %31 ], [ 0, %2 ]
  %34 = getelementptr i8, ptr %3, i64 272
  br label %36

35:
  br label %56

36:
  %37 = phi i64 [ 0, %32 ], [ %54, %52 ]
  %38 = phi i32 [ %33, %32 ], [ %53, %52 ]
  %39 = getelementptr [8 x i8], ptr poison, i64 %37
  %40 = icmp ugt i32 %38, 254
  %41 = select i1 false, i1 true, i1 %40
  br i1 %41, label %52, label %42

42:
  %43 = zext i32 %38 to i64
  %44 = getelementptr i8, ptr %34, i64 %43
  store i8 0, ptr %44, align 1
  %45 = or i32 %38, 1
  %46 = zext i32 %45 to i64
  %47 = getelementptr i8, ptr %34, i64 %46
  %48 = call i64 inttoptr (i64 115 to ptr)(ptr %47, i32 0, ptr null)
  br i1 %1, label %49, label %51

49:
  %50 = or i32 %38, %0
  br label %52

51:
  store i8 0, ptr %47, align 1
  br label %52

52:
  %53 = phi i32 [ %38, %36 ], [ %45, %51 ], [ %50, %49 ]
  %54 = or i64 %37, 1
  %55 = icmp eq i64 0, 0
  br i1 %55, label %35, label %36

56:
  store i8 0, ptr %3, align 1
  br label %56
}

declare i32 @llvm.usub.sat.i32(i32, i32)
declare i32 @llvm.umin.i32(i32, i32)
