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
; FIXME: Should be MayAlias.
; CHECK-NEXT:  NoAlias:	i32 addrspace(3)* %arg, i32 addrspace(3)* @G3
  load i32, ptr addrspace(3) %arg
  load i32, ptr addrspace(3) @G3
  ret void
}

define void @global_and_deref_or_null_load_as3(ptr %pp) {
; CHECK:     Function: global_and_deref_or_null_load_as3: 3 pointers, 0 call sites
; CHECK-NEXT:  MayAlias:	i32 addrspace(3)* %p, ptr addrspace(3)* %pp
; CHECK-NEXT:  NoAlias:	ptr addrspace(3)* %pp, i32 addrspace(3)* @G3
; FIXME: Should be MayAlias.
; CHECK-NEXT:  NoAlias:	i32 addrspace(3)* %p, i32 addrspace(3)* @G3
  %p = load ptr addrspace(3), ptr %pp, !dereferenceable_or_null !0
  load i32, ptr addrspace(3) %p
  load i32, ptr addrspace(3) @G3
  ret void
}

declare dereferenceable_or_null(8) ptr addrspace(3) @get_as3_deref_or_null8()

define void @global_and_deref_or_null_ret_as3() {
; CHECK:     Function: global_and_deref_or_null_ret_as3: 2 pointers, 1 call sites
; FIXME: Should be MayAlias.
; CHECK-NEXT:  NoAlias:	i32 addrspace(3)* %ret, i32 addrspace(3)* @G3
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
; FIXME: Should be MayAlias.
; CHECK-NEXT:  NoAlias:	i32 addrspace(5)* %obj, i32 addrspace(5)* %p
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
; FIXME: Should be MayAlias.
; CHECK-NEXT:  NoAlias:	i32* %cast, i32* @G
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

!0 = !{i64 8}
