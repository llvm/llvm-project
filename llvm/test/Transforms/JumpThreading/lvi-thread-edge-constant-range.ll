; RUN: opt -S -passes='jump-threading,correlated-propagation' %s | FileCheck %s
; RUN: opt -lvi-per-pred-ranges -S -passes='jump-threading,correlated-propagation' %s | FileCheck %s

; Removing a predecessor can narrow a cached LVI range. JumpThreading must
; invalidate that range before correlated-propagation queries it.

; CHECK-LABEL: define i32 @f(
; CHECK: chk6.b:
; CHECK-NEXT: br i1 %c1, label {{[^,]+}}, label %side.c
; CHECK-NOT: %eq6.c = icmp

declare i32 @opaque()

define i32 @f(i64 %n, i1 %c0, i1 %c1) {
entry:
  %x = trunc i64 %n to i32
  switch i32 %x, label %join [
    i32 3, label %case3
    i32 6, label %case6
  ]

case3:                                            ; preds = %entry
  %o1 = call i32 @opaque()
  br label %join

case6:                                            ; preds = %entry
  br i1 %c0, label %case6.then, label %join

case6.then:                                       ; preds = %case6
  br label %join

join:                                             ; preds = %case6.then, %case6, %case3, %entry
  %p = phi i8 [ 0, %case6 ], [ 1, %case6.then ], [ 0, %case3 ], [ 0, %entry ]
  %eq6.a = icmp eq i32 %x, 6
  %and.a = and i1 %c0, %eq6.a
  br i1 %and.a, label %mid.a, label %chk0

mid.a:                                            ; preds = %join
  br label %chk0

chk0:                                             ; preds = %mid.a, %join
  %eq0 = icmp eq i32 %x, 0
  br i1 %eq0, label %ret.a, label %chk6.b

ret.a:                                            ; preds = %chk0
  ret i32 0

chk6.b:                                           ; preds = %chk0
  %eq6.b = icmp eq i32 %x, 6
  %and.b = and i1 %c1, %eq6.b
  br i1 %and.b, label %side.b, label %chk6.c

side.b:                                           ; preds = %chk6.b
  %o2 = call i32 @opaque()
  br label %chk6.c

chk6.c:                                           ; preds = %side.b, %chk6.b
  %eq6.c = icmp eq i32 %x, 6
  br i1 %eq6.c, label %side.c, label %ret.b

side.c:                                           ; preds = %chk6.c
  %o3 = call i32 @opaque()
  ret i32 0

ret.b:                                            ; preds = %chk6.c
  ret i32 0
}
