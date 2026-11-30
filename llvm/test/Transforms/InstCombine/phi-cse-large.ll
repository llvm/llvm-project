; RUN: opt < %s -passes=instcombine -S | FileCheck %s

declare void @consume(i32)

define void @deduplicate_many_phis(i32 %choice, i32 %left, i32 %middle) {
; CHECK-LABEL: @deduplicate_many_phis(
; CHECK:       join:
; CHECK-NEXT:    %[[FIRST:[a-zA-Z0-9]+]] = phi i32
; CHECK-COUNT-32: = phi i32
; CHECK-NOT: = phi i32
; CHECK: call void @consume(i32 %[[FIRST]])
; CHECK-COUNT-32: call void @consume(i32
; CHECK-NEXT: call void @consume(i32 %[[FIRST]])
; CHECK-NEXT: call void @consume(i32 0)
entry:
  switch i32 %choice, label %slow [
    i32 0, label %a
    i32 1, label %b
  ]

a:
  br label %join

b:
  br label %join

slow:
  br label %join

join:
  %p0 = phi i32 [ %left, %a ], [ %middle, %b ], [ 0, %slow ]
  %p1 = phi i32 [ %left, %a ], [ %middle, %b ], [ 1, %slow ]
  %p2 = phi i32 [ %left, %a ], [ %middle, %b ], [ 2, %slow ]
  %p3 = phi i32 [ %left, %a ], [ %middle, %b ], [ 3, %slow ]
  %p4 = phi i32 [ %left, %a ], [ %middle, %b ], [ 4, %slow ]
  %p5 = phi i32 [ %left, %a ], [ %middle, %b ], [ 5, %slow ]
  %p6 = phi i32 [ %left, %a ], [ %middle, %b ], [ 6, %slow ]
  %p7 = phi i32 [ %left, %a ], [ %middle, %b ], [ 7, %slow ]
  %p8 = phi i32 [ %left, %a ], [ %middle, %b ], [ 8, %slow ]
  %p9 = phi i32 [ %left, %a ], [ %middle, %b ], [ 9, %slow ]
  %p10 = phi i32 [ %left, %a ], [ %middle, %b ], [ 10, %slow ]
  %p11 = phi i32 [ %left, %a ], [ %middle, %b ], [ 11, %slow ]
  %p12 = phi i32 [ %left, %a ], [ %middle, %b ], [ 12, %slow ]
  %p13 = phi i32 [ %left, %a ], [ %middle, %b ], [ 13, %slow ]
  %p14 = phi i32 [ %left, %a ], [ %middle, %b ], [ 14, %slow ]
  %p15 = phi i32 [ %left, %a ], [ %middle, %b ], [ 15, %slow ]
  %p16 = phi i32 [ %left, %a ], [ %middle, %b ], [ 16, %slow ]
  %p17 = phi i32 [ %left, %a ], [ %middle, %b ], [ 17, %slow ]
  %p18 = phi i32 [ %left, %a ], [ %middle, %b ], [ 18, %slow ]
  %p19 = phi i32 [ %left, %a ], [ %middle, %b ], [ 19, %slow ]
  %p20 = phi i32 [ %left, %a ], [ %middle, %b ], [ 20, %slow ]
  %p21 = phi i32 [ %left, %a ], [ %middle, %b ], [ 21, %slow ]
  %p22 = phi i32 [ %left, %a ], [ %middle, %b ], [ 22, %slow ]
  %p23 = phi i32 [ %left, %a ], [ %middle, %b ], [ 23, %slow ]
  %p24 = phi i32 [ %left, %a ], [ %middle, %b ], [ 24, %slow ]
  %p25 = phi i32 [ %left, %a ], [ %middle, %b ], [ 25, %slow ]
  %p26 = phi i32 [ %left, %a ], [ %middle, %b ], [ 26, %slow ]
  %p27 = phi i32 [ %left, %a ], [ %middle, %b ], [ 27, %slow ]
  %p28 = phi i32 [ %left, %a ], [ %middle, %b ], [ 28, %slow ]
  %p29 = phi i32 [ %left, %a ], [ %middle, %b ], [ 29, %slow ]
  %p30 = phi i32 [ %left, %a ], [ %middle, %b ], [ 30, %slow ]
  %p31 = phi i32 [ %left, %a ], [ %middle, %b ], [ 31, %slow ]
  %p32 = phi i32 [ %left, %a ], [ %middle, %b ], [ 32, %slow ]
  %duplicate = phi i32 [ 0, %slow ], [ %middle, %b ], [ %left, %a ]
  call void @consume(i32 %p0)
  call void @consume(i32 %p1)
  call void @consume(i32 %p2)
  call void @consume(i32 %p3)
  call void @consume(i32 %p4)
  call void @consume(i32 %p5)
  call void @consume(i32 %p6)
  call void @consume(i32 %p7)
  call void @consume(i32 %p8)
  call void @consume(i32 %p9)
  call void @consume(i32 %p10)
  call void @consume(i32 %p11)
  call void @consume(i32 %p12)
  call void @consume(i32 %p13)
  call void @consume(i32 %p14)
  call void @consume(i32 %p15)
  call void @consume(i32 %p16)
  call void @consume(i32 %p17)
  call void @consume(i32 %p18)
  call void @consume(i32 %p19)
  call void @consume(i32 %p20)
  call void @consume(i32 %p21)
  call void @consume(i32 %p22)
  call void @consume(i32 %p23)
  call void @consume(i32 %p24)
  call void @consume(i32 %p25)
  call void @consume(i32 %p26)
  call void @consume(i32 %p27)
  call void @consume(i32 %p28)
  call void @consume(i32 %p29)
  call void @consume(i32 %p30)
  call void @consume(i32 %p31)
  call void @consume(i32 %p32)
  call void @consume(i32 %duplicate)
  %same = sub i32 %p0, %duplicate
  call void @consume(i32 %same)
  ret void
}
