; RUN: opt -aa-pipeline=basic-aa -passes=aa-eval -print-all-alias-modref-info -disable-output < %s 2>&1 | FileCheck %s

; Accesses based on an sret or byref argument stay within the allocation size
; of its type. BasicAA uses that size as the size of the object the argument
; points to: it answers NoAlias when one access is larger than the object and
; the argument is noalias, and PartialAlias when an access of exactly that size
; at the argument meets another access based on it.

; CHECK-LABEL: Function: sret_larger_access
; CHECK: NoAlias: i64* %p, i8* %q
define void @sret_larger_access(ptr noalias sret(i32) align 4 %p) {
  %q = getelementptr i8, ptr %p, i64 1
  load i8, ptr %q
  load i64, ptr %p
  ret void
}

; CHECK-LABEL: Function: byref_larger_access
; CHECK: NoAlias: i64* %p, i8* %q
define void @byref_larger_access(ptr noalias byref(i32) align 4 %p) {
  %q = getelementptr i8, ptr %p, i64 1
  load i8, ptr %q
  load i64, ptr %p
  ret void
}

; dereferenceable gives only a lower bound on the object's size.
; CHECK-LABEL: Function: dereferenceable_larger_access
; CHECK: PartialAlias (off 1): i64* %p, i8* %q
define void @dereferenceable_larger_access(ptr noalias dereferenceable(4) align 4 %p) {
  %q = getelementptr i8, ptr %p, i64 1
  load i8, ptr %q
  load i64, ptr %p
  ret void
}

; CHECK-LABEL: Function: sret_whole_object
; CHECK: PartialAlias: i32* %p, i8* %q
define void @sret_whole_object(ptr sret(i32) align 4 %p, i64 %i) {
  %q = getelementptr i8, ptr %p, i64 %i
  load i32, ptr %p
  load i8, ptr %q
  ret void
}

; CHECK-LABEL: Function: byref_whole_object
; CHECK: PartialAlias: i32* %p, i8* %q
define void @byref_whole_object(ptr byref(i32) align 4 %p, i64 %i) {
  %q = getelementptr i8, ptr %p, i64 %i
  load i32, ptr %p
  load i8, ptr %q
  ret void
}

; CHECK-LABEL: Function: dereferenceable_whole_object
; CHECK: MayAlias: i32* %p, i8* %q
define void @dereferenceable_whole_object(ptr dereferenceable(4) align 4 %p, i64 %i) {
  %q = getelementptr i8, ptr %p, i64 %i
  load i32, ptr %p
  load i8, ptr %q
  ret void
}
