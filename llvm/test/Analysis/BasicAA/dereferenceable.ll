; RUN: opt -aa-pipeline=basic-aa -print-all-alias-modref-info -passes=aa-eval < %s 2>&1 | FileCheck %s

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

@G = global i32 0, align 4

define i64 @global_and_deref_arg_1(ptr dereferenceable(8) %arg) nofree nosync {
; CHECK:     Function: global_and_deref_arg_1: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i64* %arg, i32* @G
bb:
  store i64 1, ptr %arg, align 8
  store i32 0, ptr @G, align 4
  %tmp = load i64, ptr %arg, align 8
  ret i64 %tmp
}

define i32 @global_and_deref_arg_2(ptr dereferenceable(8) %arg) nofree nosync {
; CHECK:     Function: global_and_deref_arg_2: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i32* %arg, i32* @G
bb:
  store i32 1, ptr %arg, align 8
  store i32 0, ptr @G, align 4
  %tmp = load i32, ptr %arg, align 8
  ret i32 %tmp
}

define i32 @byval_and_deref_arg_1(ptr byval(i32) %obj, ptr dereferenceable(8) %arg) nofree nosync {
; CHECK:     Function: byval_and_deref_arg_1: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i64* %arg, i32* %obj
bb:
  store i32 1, ptr %obj, align 4
  store i64 0, ptr %arg, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}

define i32 @byval_and_deref_arg_2(ptr byval(i32) %obj, ptr dereferenceable(8) %arg) nofree nosync {
; CHECK:     Function: byval_and_deref_arg_2: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i32* %arg, i32* %obj
bb:
  store i32 1, ptr %obj, align 4
  store i32 0, ptr %arg, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}

declare dereferenceable(8) ptr @get_i32_deref8()
declare dereferenceable(8) ptr @get_i64_deref8()
declare void @unknown(ptr)

define i32 @local_and_deref_ret_1() {
; CHECK:     Function: local_and_deref_ret_1: 2 pointers, 2 call sites
; CHECK-NEXT:  NoAlias:	i32* %obj, i64* %ret
bb:
  %obj = alloca i32
  call void @unknown(ptr %obj)
  %ret = call dereferenceable(8) ptr @get_i64_deref8()
  store i32 1, ptr %obj, align 4
  store i64 0, ptr %ret, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}

define i32 @local_and_deref_ret_2() {
; CHECK:     Function: local_and_deref_ret_2: 2 pointers, 2 call sites
; CHECK-NEXT:  NoAlias:	i32* %obj, i32* %ret
bb:
  %obj = alloca i32
  call void @unknown(ptr %obj)
  %ret = call dereferenceable(8) ptr @get_i32_deref8()
  store i32 1, ptr %obj, align 4
  store i32 0, ptr %ret, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}


; Baseline tests, same as above but with 2 instead of 8 dereferenceable bytes.

define i64 @global_and_deref_arg_non_deref_1(ptr dereferenceable(2) %arg) nofree nosync {
; CHECK:     Function: global_and_deref_arg_non_deref_1: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i64* %arg, i32* @G
bb:
  store i64 1, ptr %arg, align 8
  store i32 0, ptr @G, align 4
  %tmp = load i64, ptr %arg, align 8
  ret i64 %tmp
}

define i32 @global_and_deref_arg_non_deref_2(ptr dereferenceable(2) %arg) nofree nosync {
; CHECK:     Function: global_and_deref_arg_non_deref_2: 2 pointers, 0 call sites
; Different result than above (see @global_and_deref_arg_2).
; CHECK-NEXT:  MayAlias:	i32* %arg, i32* @G
bb:
  store i32 1, ptr %arg, align 8
  store i32 0, ptr @G, align 4
  %tmp = load i32, ptr %arg, align 8
  ret i32 %tmp
}

define i32 @byval_and_deref_arg_non_deref_1(ptr byval(i32) %obj, ptr dereferenceable(2) %arg) nofree nosync {
; CHECK:     Function: byval_and_deref_arg_non_deref_1: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i64* %arg, i32* %obj
bb:
  store i32 1, ptr %obj, align 4
  store i64 0, ptr %arg, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}

define i32 @byval_and_deref_arg_non_deref_2(ptr byval(i32) %obj, ptr dereferenceable(2) %arg) nofree nosync {
; CHECK:     Function: byval_and_deref_arg_non_deref_2: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i32* %arg, i32* %obj
bb:
  store i32 1, ptr %obj, align 4
  store i32 0, ptr %arg, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}

declare dereferenceable(2) ptr @get_i32_deref2()
declare dereferenceable(2) ptr @get_i64_deref2()

define i32 @local_and_deref_ret_non_deref_1() {
; CHECK:     Function: local_and_deref_ret_non_deref_1: 2 pointers, 2 call sites
; CHECK-NEXT:  NoAlias:	i32* %obj, i64* %ret
bb:
  %obj = alloca i32
  call void @unknown(ptr %obj)
  %ret = call dereferenceable(2) ptr @get_i64_deref2()
  store i32 1, ptr %obj, align 4
  store i64 0, ptr %ret, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}

define i32 @local_and_deref_ret_non_deref_2() {
; CHECK:     Function: local_and_deref_ret_non_deref_2: 2 pointers, 2 call sites
; Different result than above (see @local_and_deref_ret_2).
; CHECK-NEXT:  MayAlias:	i32* %obj, i32* %ret
bb:
  %obj = alloca i32
  call void @unknown(ptr %obj)
  %ret = call dereferenceable(2) ptr @get_i32_deref2()
  store i32 1, ptr %obj, align 4
  store i32 0, ptr %ret, align 8
  %tmp = load i32, ptr %obj, align 4
  ret i32 %tmp
}

; dereferenceable_or_null(N) implies N dereferenceable bytes only where null is
; not a valid address: in address space 0, unless the function has
; null_pointer_is_valid. Elsewhere the pointer may be null and still point to an
; object at address 0 that is smaller than N bytes.
; https://github.com/llvm/llvm-project/issues/254928

@G3 = addrspace(3) global i32 0, align 4

define void @global_and_deref_or_null_arg(ptr dereferenceable_or_null(8) %arg) {
; CHECK:     Function: global_and_deref_or_null_arg: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i32* %arg, i32* @G
  load i32, ptr %arg
  load i32, ptr @G
  ret void
}

define void @global_and_deref_or_null_arg_null_is_valid(ptr dereferenceable_or_null(8) %arg) null_pointer_is_valid {
; CHECK:     Function: global_and_deref_or_null_arg_null_is_valid: 2 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i32* %arg, i32* @G
  load i32, ptr %arg
  load i32, ptr @G
  ret void
}

define void @global_and_deref_arg_as3(ptr addrspace(3) dereferenceable(8) %arg) {
; CHECK:     Function: global_and_deref_arg_as3: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i32 addrspace(3)* %arg, i32 addrspace(3)* @G3
  load i32, ptr addrspace(3) %arg
  load i32, ptr addrspace(3) @G3
  ret void
}

define void @global_and_deref_or_null_arg_as3(ptr addrspace(3) dereferenceable_or_null(8) %arg) {
; CHECK:     Function: global_and_deref_or_null_arg_as3: 2 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i32 addrspace(3)* %arg, i32 addrspace(3)* @G3
  load i32, ptr addrspace(3) %arg
  load i32, ptr addrspace(3) @G3
  ret void
}

define void @global_and_deref_or_null_load_as3(ptr %pp) {
; CHECK:     Function: global_and_deref_or_null_load_as3: 3 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i32 addrspace(3)* %p, ptr addrspace(3)* %pp
; CHECK-NEXT:  NoAlias:	ptr addrspace(3)* %pp, i32 addrspace(3)* @G3
; CHECK-NEXT:  MayAlias:	i32 addrspace(3)* %p, i32 addrspace(3)* @G3
  %p = load ptr addrspace(3), ptr %pp, !dereferenceable_or_null !0
  load i32, ptr addrspace(3) %p
  load i32, ptr addrspace(3) @G3
  ret void
}

declare dereferenceable_or_null(8) ptr addrspace(3) @get_as3_deref_or_null8()

define void @global_and_deref_or_null_ret_as3() {
; CHECK:     Function: global_and_deref_or_null_ret_as3: 2 pointers, 1 call sites
; CHECK-NEXT:  MayAlias:	i32 addrspace(3)* %ret, i32 addrspace(3)* @G3
  %ret = call ptr addrspace(3) @get_as3_deref_or_null8()
  load i32, ptr addrspace(3) %ret
  load i32, ptr addrspace(3) @G3
  ret void
}

declare void @unknown_as5(ptr addrspace(5))

define void @local_and_deref_or_null_load_as5(ptr %pp) {
; CHECK:     Function: local_and_deref_or_null_load_as5: 3 pointers, 1 call sites
; CHECK-NEXT:  MayAlias:	i32 addrspace(5)* %p, ptr addrspace(5)* %pp
; CHECK-NEXT:  NoAlias:	i32 addrspace(5)* %obj, ptr addrspace(5)* %pp
; CHECK-NEXT:  MayAlias:	i32 addrspace(5)* %obj, i32 addrspace(5)* %p
  %obj = alloca i32, addrspace(5)
  call void @unknown_as5(ptr addrspace(5) %obj)
  %p = load ptr addrspace(5), ptr %pp, !dereferenceable_or_null !0
  load i32, ptr addrspace(5) %p
  load i32, ptr addrspace(5) %obj
  ret void
}

; The address space of the pointer that carries the attribute decides, not
; that of the access.

define void @global_and_deref_or_null_arg_as3_cast(ptr addrspace(3) dereferenceable_or_null(8) %arg) {
; CHECK:     Function: global_and_deref_or_null_arg_as3_cast: 2 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i32* %cast, i32* @G
  %cast = addrspacecast ptr addrspace(3) %arg to ptr
  load i32, ptr %cast
  load i32, ptr @G
  ret void
}

define void @global_as3_and_deref_or_null_arg_cast(ptr dereferenceable_or_null(8) %arg) {
; CHECK:     Function: global_as3_and_deref_or_null_arg_cast: 2 pointers, 0 call sites
; CHECK-NEXT:  NoAlias:	i32 addrspace(3)* %cast, i32 addrspace(3)* @G3
  %cast = addrspacecast ptr %arg to ptr addrspace(3)
  load i32, ptr addrspace(3) %cast
  load i32, ptr addrspace(3) @G3
  ret void
}

; The pointer arguments below have an sret, byref, inalloca, byval or
; preallocated type. https://github.com/llvm/llvm-project/issues/249758

declare ptr @id(ptr)

; The accesses overlap at byte 1, within the dereferenceable bytes of %p.
define void @sret_deref_arg(ptr noalias sret(i32) dereferenceable(8) %p) {
; CHECK:     Function: sret_deref_arg: 2 pointers, 0 call sites
; CHECK-NEXT:  PartialAlias (off 1):	i16* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 1
  load i16, ptr %p
  load i8, ptr %q
  ret void
}

define void @byref_deref_arg(ptr noalias byref(i32) dereferenceable(8) %p) {
; CHECK:     Function: byref_deref_arg: 2 pointers, 0 call sites
; CHECK-NEXT:  PartialAlias (off 1):	i16* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 1
  load i16, ptr %p
  load i8, ptr %q
  ret void
}

define void @inalloca_deref_arg(ptr noalias inalloca(i32) dereferenceable(8) %p) {
; CHECK:     Function: inalloca_deref_arg: 2 pointers, 0 call sites
; CHECK-NEXT:  PartialAlias (off 1):	i16* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 1
  load i16, ptr %p
  load i8, ptr %q
  ret void
}

; The access through %p is larger than the type of %p.
define void @sret_larger_access(ptr noalias sret(i32) %p) {
; CHECK:     Function: sret_larger_access: 2 pointers, 0 call sites
; CHECK-NEXT:  PartialAlias (off 1):	i64* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 1
  load i64, ptr %p
  load i8, ptr %q
  ret void
}

define void @byval_larger_access(ptr byval(i32) %p) {
; CHECK:     Function: byval_larger_access: 2 pointers, 0 call sites
; CHECK-NEXT:  PartialAlias (off 1):	i64* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 1
  load i64, ptr %p
  load i8, ptr %q
  ret void
}

define void @preallocated_larger_access(ptr noalias preallocated(i32) %p) {
; CHECK:     Function: preallocated_larger_access: 2 pointers, 0 call sites
; CHECK-NEXT:  PartialAlias (off 1):	i64* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 1
  load i64, ptr %p
  load i8, ptr %q
  ret void
}

; %r is %p passed through a call, through memory or through inttoptr, and
; has more dereferenceable bytes than the type of %p. The accesses through %p
; and %r are at the same address.
define void @sret_call_deref(ptr noalias sret(i32) %p) {
; CHECK:     Function: sret_call_deref: 2 pointers, 1 call sites
; CHECK-NEXT:  MayAlias:	i8* %p, i8* %r
  %r = call dereferenceable(16) ptr @id(ptr %p)
  load i8, ptr %r
  load i8, ptr %p
  ret void
}

define void @sret_load_deref(ptr noalias sret(i32) %p, ptr %slot) {
; CHECK:     Function: sret_load_deref: 3 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i8* %r, ptr* %slot
; CHECK-NEXT:  NoAlias:	i8* %p, ptr* %slot
; CHECK-NEXT:  MayAlias:	i8* %p, i8* %r
  store ptr %p, ptr %slot
  %r = load ptr, ptr %slot, !dereferenceable !1
  load i8, ptr %r
  load i8, ptr %p
  ret void
}

define void @sret_inttoptr_deref(ptr noalias sret(i32) %p) {
; CHECK:     Function: sret_inttoptr_deref: 2 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i8* %p, i8* %r
  %a = ptrtoint ptr %p to i64
  %r = inttoptr i64 %a to ptr, !dereferenceable !1
  load i8, ptr %r
  load i8, ptr %p
  ret void
}

define void @byref_call_deref(ptr noalias byref(i32) %p) {
; CHECK:     Function: byref_call_deref: 2 pointers, 1 call sites
; CHECK-NEXT:  MayAlias:	i8* %p, i8* %r
  %r = call dereferenceable(16) ptr @id(ptr %p)
  load i8, ptr %r
  load i8, ptr %p
  ret void
}

define void @inalloca_call_deref(ptr noalias inalloca(i32) %p) {
; CHECK:     Function: inalloca_call_deref: 2 pointers, 1 call sites
; CHECK-NEXT:  MayAlias:	i8* %p, i8* %r
  %r = call dereferenceable(16) ptr @id(ptr %p)
  load i8, ptr %r
  load i8, ptr %p
  ret void
}

define void @byval_call_deref(ptr byval(i32) %p) {
; CHECK:     Function: byval_call_deref: 2 pointers, 1 call sites
; CHECK-NEXT:  NoAlias:	i8* %p, i8* %r
  %r = call dereferenceable(16) ptr @id(ptr %p)
  load i8, ptr %r
  load i8, ptr %p
  ret void
}

define void @preallocated_call_deref(ptr noalias preallocated(i32) %p) {
; CHECK:     Function: preallocated_call_deref: 2 pointers, 1 call sites
; CHECK-NEXT:  NoAlias:	i8* %p, i8* %r
  %r = call dereferenceable(16) ptr @id(ptr %p)
  load i8, ptr %r
  load i8, ptr %p
  ret void
}

; The access through %p has the size of the type of %p.
define void @sret_type_size_access(ptr sret(i32) %p, i64 %i) {
; CHECK:     Function: sret_type_size_access: 2 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i32* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  load i32, ptr %p
  load i8, ptr %q
  ret void
}

define void @byval_type_size_access(ptr byval(i32) %p, i64 %i) {
; CHECK:     Function: byval_type_size_access: 2 pointers, 0 call sites
; CHECK-NEXT:  PartialAlias:	i32* %p, i8* %q
  %q = getelementptr inbounds i8, ptr %p, i64 %i
  load i32, ptr %p
  load i8, ptr %q
  ret void
}

!0 = !{i64 8}
!1 = !{i64 16}
