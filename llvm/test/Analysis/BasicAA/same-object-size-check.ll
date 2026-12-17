; RUN: opt < %s -aa-pipeline=basic-aa -passes=aa-eval -print-all-alias-modref-info -disable-output 2>&1 | FileCheck %s --check-prefix=AA
; RUN: opt < %s -aa-pipeline=basic-aa -passes=dse -S | FileCheck %s --check-prefix=DSE

target datalayout = "e-m:e-i64:64-n8:16:32:64-S128"

declare void @clobber(ptr) memory(argmem: readwrite)
declare void @use(ptr) memory(argmem: read)

; Overlapping constant GEPs on the same object where one access exceeds the
; aligned object size must still return NoAlias (overriding PartialAlias) after
; deferring same-object size checks past aliasCheckRecursive().
; AA-LABEL: Function: same_obj_overlapping_oversized: 2 pointers, 0 call sites
; AA-NEXT:  NoAlias:	i32* %a, i64* %p1
define void @same_obj_overlapping_oversized() {
  %a = alloca [4 x i8], align 4
  %p1 = getelementptr i8, ptr %a, i64 2
  load i32, ptr %a, align 4
  load i64, ptr %p1, align 1
  ret void
}

; Identical non-zero constant GEPs on the same object where one access exceeds
; the aligned object size must still return NoAlias (overriding MustAlias).
; AA-LABEL: Function: same_obj_same_offset_geps_oversized: 2 pointers, 0 call sites
; AA-NEXT:  NoAlias:	i32* %p1, i64* %p2
define void @same_obj_same_offset_geps_oversized() {
  %a = alloca [4 x i8], align 4
  %p1 = getelementptr i8, ptr %a, i64 2
  %p2 = getelementptr i8, ptr %a, i64 2
  load i32, ptr %p1, align 1
  load i64, ptr %p2, align 1
  ret void
}

; Variable-offset GEPs on the same object where an access exceeds the object
; size must still return NoAlias (both when the smaller access equals the
; object size -> PartialAlias and when it is strictly smaller -> MayAlias).
; AA-LABEL: Function: same_obj_variable_gep_oversized: 3 pointers, 0 call sites
; AA-NEXT:  PartialAlias:	i32* %p1, i16* %p2
; AA-NEXT:  NoAlias:	i32* %p1, i64* %p3
; AA-NEXT:  NoAlias:	i16* %p2, i64* %p3
define void @same_obj_variable_gep_oversized(i64 %i, i64 %j, i64 %k) {
  %a = alloca [4 x i8], align 4
  %p1 = getelementptr i8, ptr %a, i64 %i
  %p2 = getelementptr i8, ptr %a, i64 %j
  %p3 = getelementptr i8, ptr %a, i64 %k
  load i32, ptr %p1, align 1
  load i16, ptr %p2, align 1
  load i64, ptr %p3, align 1
  ret void
}

; Queries involving LocationSize::beforeOrAfterPointer() (via argmemonly call
; ModRef) with a precise size on the other side must check same-object sizes
; before size canonicalization so an oversized access returns NoModRef without
; poisoning BatchAA's AliasCache for a valid smaller access on the same pointer.
; AA-LABEL: Function: same_obj_before_or_after_oversized_first: 2 pointers, 2 call sites
; AA-NEXT:  MustAlias:	i64* %p, i32* %p
; AA-NEXT:  Just Ref:  Ptr: i32* %p	<->  call void @use(ptr %a)
; AA-NEXT:  NoModRef:  Ptr: i64* %p	<->  call void @use(ptr %a)
; AA-NEXT:  Both ModRef:  Ptr: i32* %p	<->  call void @clobber(ptr %a)
; AA-NEXT:  NoModRef:  Ptr: i64* %p	<->  call void @clobber(ptr %a)
; DSE-LABEL: define void @same_obj_before_or_after_oversized_first(
; DSE-NEXT:    %p = getelementptr i8, ptr %a, i64 %i
; DSE-NEXT:    store i32 2, ptr %p, align 1
; DSE-NEXT:    call void @use(ptr %a)
; DSE-NEXT:    call void @clobber(ptr %a)
; DSE-NEXT:    ret void
define void @same_obj_before_or_after_oversized_first(ptr byval([4 x i8]) align 4 %a, i64 %i) {
  %p = getelementptr i8, ptr %a, i64 %i
  store i32 2, ptr %p, align 1
  call void @use(ptr %a)
  store i64 1, ptr %p, align 1
  call void @clobber(ptr %a)
  ret void
}

; Reverse order: DSE queries the valid i32 store before the oversized i64 store,
; verifying a cached MayAlias for (afterPointer, afterPointer) does not mask
; NoAlias for the oversized precise query.
; AA-LABEL: Function: same_obj_before_or_after_valid_first: 2 pointers, 2 call sites
; AA-NEXT:  MustAlias:	i32* %p, i64* %p
; AA-NEXT:  NoModRef:  Ptr: i64* %p	<->  call void @use(ptr %a)
; AA-NEXT:  Just Ref:  Ptr: i32* %p	<->  call void @use(ptr %a)
; AA-NEXT:  NoModRef:  Ptr: i64* %p	<->  call void @clobber(ptr %a)
; AA-NEXT:  Both ModRef:  Ptr: i32* %p	<->  call void @clobber(ptr %a)
; DSE-LABEL: define void @same_obj_before_or_after_valid_first(
; DSE-NEXT:    %p = getelementptr i8, ptr %a, i64 %i
; DSE-NEXT:    store i32 2, ptr %p, align 1
; DSE-NEXT:    call void @use(ptr %a)
; DSE-NEXT:    store i32 4, ptr %p, align 1
; DSE-NEXT:    call void @clobber(ptr %a)
; DSE-NEXT:    ret void
define void @same_obj_before_or_after_valid_first(ptr byval([4 x i8]) align 4 %a, i64 %i) {
  %p = getelementptr i8, ptr %a, i64 %i
  store i64 1, ptr %p, align 1
  store i32 2, ptr %p, align 1
  call void @use(ptr %a)
  store i64 3, ptr %p, align 1
  store i32 4, ptr %p, align 1
  call void @clobber(ptr %a)
  ret void
}

; When neither size is precise (both beforeOrAfterPointer), dereferenceable
; bytes larger than the object size must still prove NoModRef on the deferred
; same-object path.
; AA-LABEL: Function: same_obj_before_or_after_imprecise_deref: 0 pointers, 2 call sites
; AA-NEXT:  NoModRef:   call void @clobber(ptr %a) <->   call void @use(ptr %p)
; AA-NEXT:  NoModRef:   call void @use(ptr %p) <->   call void @clobber(ptr %a)
define void @same_obj_before_or_after_imprecise_deref(ptr byval([4 x i8]) align 4 dereferenceable(8) %a, i64 %i) {
  %p = getelementptr i8, ptr %a, i64 %i
  call void @clobber(ptr %a)
  call void @use(ptr %p)
  ret void
}

; Disjoint constant GEPs on the same object take the fast path and return
; NoAlias.
; AA-LABEL: Function: same_obj_disjoint_geps: 2 pointers, 0 call sites
; AA-NEXT:  NoAlias:	i32* %p0, i32* %p1
define void @same_obj_disjoint_geps() {
  %a = alloca [8 x i8], align 4
  %p0 = getelementptr i8, ptr %a, i64 0
  %p1 = getelementptr i8, ptr %a, i64 4
  load i32, ptr %p0, align 4
  load i32, ptr %p1, align 4
  ret void
}
