; RUN: opt < %s -aa-pipeline=basic-aa -passes=aa-eval -print-all-alias-modref-info -disable-output 2>&1 | FileCheck %s

; For two GEPs with the same offset, BasicAA asks whether their bases alias.
; Nothing is accessed at the bases, so they may be outside of their objects. The
; base of an inbounds GEP is only known to be in bounds if the GEP has a non-zero
; offset.
; See https://github.com/llvm/llvm-project/issues/255428.

@a = global [4 x i32] zeroinitializer
@b = global [4 x i32] zeroinitializer

declare ptr @get.ptr()

; %x may be @a - 4, and then %p and %q are both @a for %i == 4.
; CHECK-LABEL: Function: base_is_argument
; CHECK: MayAlias: i32* %p, i32* %q
define void @base_is_argument(ptr %x, i1 %c, i64 %i) {
  %a.minus4 = getelementptr i8, ptr @a, i64 -4
  %b.minus4 = getelementptr i8, ptr @b, i64 -4
  %m = select i1 %c, ptr %a.minus4, ptr %b.minus4
  %p = getelementptr i8, ptr %x, i64 %i
  %q = getelementptr i8, ptr %m, i64 %i
  load i32, ptr %p
  load i32, ptr %q
  ret void
}

; CHECK-LABEL: Function: base_is_phi
; CHECK: MayAlias: i32* %p, i32* %q
define void @base_is_phi(ptr %x, i1 %c, i64 %i) {
entry:
  %a.minus4 = getelementptr i8, ptr @a, i64 -4
  %b.minus4 = getelementptr i8, ptr @b, i64 -4
  br i1 %c, label %join, label %else

else:
  br label %join

join:
  %m = phi ptr [ %a.minus4, %entry ], [ %b.minus4, %else ]
  %p = getelementptr i8, ptr %x, i64 %i
  %q = getelementptr i8, ptr %m, i64 %i
  load i32, ptr %p
  load i32, ptr %q
  ret void
}

; The same with a constant offset.
; CHECK-LABEL: Function: constant_offset
; CHECK: MayAlias: i32* %p, i32* %q
define void @constant_offset(ptr %x, i1 %c) {
  %a.minus4 = getelementptr i8, ptr @a, i64 -4
  %b.minus4 = getelementptr i8, ptr @b, i64 -4
  %m = select i1 %c, ptr %a.minus4, ptr %b.minus4
  %p = getelementptr i8, ptr %x, i64 4
  %q = getelementptr i8, ptr %m, i64 4
  load i32, ptr %p
  load i32, ptr %q
  ret void
}

; %x1 may be @a - 4 if %z is zero: a GEP with all-zero indices is always
; inbounds.
; CHECK-LABEL: Function: zero_index
; CHECK: MayAlias: i32* %p, i32* %q
define void @zero_index(ptr %x1, ptr %x2, i1 %c, i1 %d, i64 %z) {
  %a.minus4 = getelementptr i8, ptr @a, i64 -4
  %b.minus4 = getelementptr i8, ptr @b, i64 -4
  %a1 = getelementptr i8, ptr %a.minus4, i64 %z
  %b1 = getelementptr i8, ptr %b.minus4, i64 %z
  %m = select i1 %c, ptr %a1, ptr %b1
  %y1 = getelementptr inbounds i8, ptr %x1, i64 %z
  %y2 = getelementptr inbounds i8, ptr %x2, i64 %z
  %n = select i1 %d, ptr %y1, ptr %y2
  %p = getelementptr i8, ptr %n, i64 4
  %q = getelementptr i8, ptr %m, i64 4
  load i32, ptr %p
  load i32, ptr %q
  ret void
}

; %x1 may be @a - 4 if %z is -4.
; CHECK-LABEL: Function: zero_sum_index
; CHECK: MayAlias: i32* %p, i32* %q
define void @zero_sum_index(ptr %x1, ptr %x2, i1 %c, i1 %d, i64 %z, i64 %i) {
  %z4 = add nsw i64 %z, 4
  %m1 = getelementptr inbounds i8, ptr %x1, i64 %z4
  %m2 = getelementptr inbounds i8, ptr %x2, i64 %z4
  %n1 = getelementptr i8, ptr @a, i64 %z
  %n2 = getelementptr i8, ptr @b, i64 %z
  %m = select i1 %c, ptr %m1, ptr %m2
  %n = select i1 %d, ptr %n1, ptr %n2
  %p = getelementptr i8, ptr %m, i64 %i
  %q = getelementptr i8, ptr %n, i64 %i
  load i32, ptr %p
  load i32, ptr %q
  ret void
}

; The inbounds GEP of each arm has a non-zero offset, so its base is inside of
; its object, and the arms stay NoAlias.
; CHECK-LABEL: Function: nonzero_inbounds_offset
; CHECK: NoAlias: i32* %p, i32* %q
define void @nonzero_inbounds_offset(i1 %c, i1 %d, i64 %i) {
  %r1 = call ptr @get.ptr()
  %r2 = call ptr @get.ptr()
  %m1 = getelementptr inbounds i8, ptr %r1, i64 4
  %m2 = getelementptr inbounds i8, ptr %r2, i64 8
  %m = select i1 %c, ptr %m1, ptr %m2
  %n = select i1 %d, ptr @a, ptr @b
  %p = getelementptr i8, ptr %m, i64 %i
  %q = getelementptr i8, ptr %n, i64 %i
  load i32, ptr %p
  load i32, ptr %q
  ret void
}

; %p is accessed, so %r is inside of its object even if both indices are zero,
; and this could be NoAlias.
; CHECK-LABEL: Function: variable_index_accessed
; CHECK: MayAlias: i32* %p, i32* %q
define void @variable_index_accessed(i64 %x) {
  %r = call ptr @get.ptr()
  %p = getelementptr inbounds { i32, i32 }, ptr %r, i64 %x, i32 1
  %q = getelementptr inbounds { i32, i32 }, ptr @a, i64 %x
  load i32, ptr %p
  load i32, ptr %q
  ret void
}
