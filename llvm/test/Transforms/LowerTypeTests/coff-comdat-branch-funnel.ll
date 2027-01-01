; REQUIRES: x86-registered-target
; RUN: opt -S -passes=lowertypetests %s | FileCheck %s

;; The code generator must accept the module. Before the correction, llc
;; stopped with this message:
;;
;;   LLVM ERROR: Associative COMDAT symbol 'vt1' is not a key for its COMDAT.
; RUN: opt -passes=lowertypetests %s | llc -filetype=null

;; For a branch funnel, the pass moves the virtual tables of the branch funnel
;; into a combined global. No type test is necessary for that.
;; WholeProgramDevirt makes a branch funnel for a virtual call that has a small
;; number of targets.

target datalayout = "e-p:64:64"
target triple = "x86_64-pc-windows-msvc"

; CHECK-NOT: = comdat

$vt1 = comdat any
$vt2 = comdat any

;; @vt1 moves and @member1 stays. The key is then not in the COMDAT. Thus the
;; pass removes the COMDAT from @member1.
; CHECK: @member1 = private global i8 1{{$}}
; CHECK: @[[#G:]] = private constant { [1 x ptr], [0 x i8], [1 x ptr] } { [1 x ptr] [ptr @f1], [0 x i8] zeroinitializer, [1 x ptr] [ptr @f2] }, align 8{{$}}
; CHECK: @vt1 = linkonce_odr alias [1 x ptr], ptr @[[#G]]{{$}}
; CHECK: @vt2 = linkonce_odr alias [1 x ptr], getelementptr inbounds (i8, ptr @[[#G]], i64 8){{$}}
@vt1 = linkonce_odr constant [1 x ptr] [ptr @f1], comdat, !type !0
@vt2 = linkonce_odr constant [1 x ptr] [ptr @f2], comdat, !type !0
@member1 = private global i8 1, comdat($vt1)

define i32 @f1(ptr %this, i32 %x) {
  ret i32 %x
}

define i32 @f2(ptr %this, i32 %x) {
  %r = add i32 %x, 1
  ret i32 %r
}

define hidden void @branch_funnel(ptr nest %0, ...) {
  musttail call void (...) @llvm.icall.branch.funnel(ptr %0, ptr @vt1, ptr @f1, ptr @vt2, ptr @f2, ...)
  ret void
}

declare void @llvm.icall.branch.funnel(...)

!0 = !{i64 0, !"typeid"}
