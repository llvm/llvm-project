; RUN: split-file %s %t
; RUN: opt -passes=inferattrs -mtriple=x86_64-unknown-linux-gnu -S < %t/lp64.ll | FileCheck %s --check-prefix=LP64
; RUN: opt -passes=inferattrs -mtriple=x86_64-w64-windows-gnu -S < %t/llp64.ll | FileCheck %s --check-prefix=LLP64
; RUN: opt -passes='inferattrs,early-cse,gvn' -mtriple=x86_64-unknown-linux-gnu -S < %t/lp64.ll | FileCheck %s --check-prefix=STRICT

; RUN: opt -passes='inferattrs,early-cse,gvn,instcombine' -mtriple=x86_64-unknown-linux-gnu -S < %t/lp64.ll | FileCheck %s --check-prefix=LOADS

;--- lp64.ll
; LP64: declare i64 @lrint(double) #[[ATTR:[0-9]+]]
; LP64: declare i64 @lrintf(float) #[[ATTR]]
; LP64: attributes #[[ATTR]] = { {{.*}}memory(inaccessiblemem: readwrite, errnomem: write){{.*}} }
declare i64 @lrint(double)
declare i64 @lrintf(float)
declare void @llvm.set.rounding(i32)

; A strict caller can change the rounding mode between identical arguments.
; STRICT-LABEL: define i64 @round_twice(
; STRICT: call void @llvm.set.rounding(i32 0)
; STRICT: call i64 @lrint(double %x)
; STRICT: call void @llvm.set.rounding(i32 2)
; STRICT: call i64 @lrint(double %x)
define i64 @round_twice(double %x) strictfp {
  call void @llvm.set.rounding(i32 0)
  %a = call i64 @lrint(double %x) strictfp
  call void @llvm.set.rounding(i32 2)
  %b = call i64 @lrint(double %x) strictfp
  %sum = add i64 %a, %b
  ret i64 %sum
}

@ordinary = global i64 0

; An ordinary global cannot be clobbered by the libcall.
; LOADS-LABEL: define i64 @load_around_lrint(
; LOADS-NOT: load
; LOADS: %rounded = call i64 @lrint(double %x)
; LOADS-NEXT: ret i64 %rounded
define i64 @load_around_lrint(double %x) {
  %before = load i64, ptr @ordinary
  %rounded = call i64 @lrint(double %x)
  %after = load i64, ptr @ordinary
  %diff = sub i64 %after, %before
  %result = add i64 %rounded, %diff
  ret i64 %result
}

;--- llp64.ll
; LLP64: declare i32 @lrint(double) #[[ATTR:[0-9]+]]
; LLP64: declare i32 @lrintf(float) #[[ATTR]]
; LLP64: attributes #[[ATTR]] = { {{.*}}memory(inaccessiblemem: readwrite, errnomem: write){{.*}} }
declare i32 @lrint(double)
declare i32 @lrintf(float)
