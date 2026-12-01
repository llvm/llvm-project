; RUN: llc -O1 -verify-machineinstrs -mtriple=aarch64-pc-windows-msvc %s -o - | FileCheck %s

; The catch return target is passed in x0, but the payload returned by
; get_payload in x0 must be stored before that register is reused.
; CHECK:      // %after1
; CHECK-NEXT: stur x0, [x29, #-8]
; CHECK-NEXT: adrp x0, [[DEST:.LBB0_[0-9]+]]
; CHECK-NEXT: add x0, x0, :lo12:[[DEST]]
; CHECK:      // %after2
; CHECK-NEXT: stur x0, [x29, #-8]
; CHECK-NEXT: adrp x0, [[DEST]]
; CHECK-NEXT: add x0, x0, :lo12:[[DEST]]

declare i32 @__CxxFrameHandler3(...)
declare void @may_throw()
declare { ptr, ptr } @get_payload()
declare void @consume(ptr, ptr)
declare void @abort() noreturn

define void @test() personality ptr @__CxxFrameHandler3 {
entry:
  %payload = alloca ptr, align 8
  invoke void @may_throw()
          to label %normal unwind label %dispatch

dispatch:
  %cs = catchswitch within none [label %catch1, label %catch2] unwind to caller

catch1:
  %cp1 = catchpad within %cs [ptr null, i32 0, ptr null]
  %result1 = invoke { ptr, ptr } @get_payload() [ "funclet"(token %cp1) ]
             to label %after1 unwind label %terminate1

terminate1:
  %ts1 = catchswitch within %cp1 [label %term1] unwind to caller

term1:
  %tc1 = catchpad within %ts1 [ptr null, i32 64, ptr null]
  call void @abort() [ "funclet"(token %tc1) ]
  unreachable

after1:
  %first1 = extractvalue { ptr, ptr } %result1, 0
  store ptr %first1, ptr %payload, align 8
  catchret from %cp1 to label %done

catch2:
  %cp2 = catchpad within %cs [ptr null, i32 64, ptr null]
  %result2 = invoke { ptr, ptr } @get_payload() [ "funclet"(token %cp2) ]
             to label %after2 unwind label %terminate2

terminate2:
  %ts2 = catchswitch within %cp2 [label %term2] unwind to caller

term2:
  %tc2 = catchpad within %ts2 [ptr null, i32 64, ptr null]
  call void @abort() [ "funclet"(token %tc2) ]
  unreachable

after2:
  %first2 = extractvalue { ptr, ptr } %result2, 0
  store ptr %first2, ptr %payload, align 8
  catchret from %cp2 to label %done

normal:
  ret void

done:
  %pair = phi { ptr, ptr } [ %result1, %after1 ], [ %result2, %after2 ]
  %first = load ptr, ptr %payload, align 8
  %second = extractvalue { ptr, ptr } %pair, 1
  call void @consume(ptr %first, ptr %second)
  ret void
}
