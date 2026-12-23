; RUN: llc -mtriple x86_64-pc-linux < %s | FileCheck %s

; Check that ELF constructor/destructor slots stay in the same COMDAT group as
; the associated global they reference.
;
; LTO can rename an internal associated global (e.g. asan.module_ctor.2) while
; keeping its COMDAT group name (asan.module_ctor). The associated global may
; also differ from the function (GV != S.Func) or be a GlobalAlias. In all
; cases the .init_array/.fini_array slot must use the COMDAT group of the
; associated global's definition.

$asan.module_ctor = comdat any
$asan.module_dtor = comdat any
$g = comdat any
$alias_group = comdat any

@g = global i32 0, comdat($g)
@alias_var = global i32 0, comdat($alias_group)
@ctor_alias = internal alias void (), ptr @ctor
@dtor_alias = internal alias void (), ptr @dtor
@alias_entry = internal alias void (), ptr @alias_target

@llvm.global_ctors = appending global [6 x { i32, ptr, ptr }] [
  { i32, ptr, ptr } { i32 1, ptr @asan.module_ctor, ptr @asan.module_ctor },
  { i32, ptr, ptr } { i32 1, ptr @asan.module_ctor.2, ptr @asan.module_ctor.2 },
  { i32, ptr, ptr } { i32 10, ptr @ctor, ptr @g },
  { i32, ptr, ptr } { i32 10, ptr @ctor, ptr @ctor_alias },
  { i32, ptr, ptr } { i32 10, ptr @ctor_alias, ptr @g },
  { i32, ptr, ptr } { i32 20, ptr @plain_ctor, ptr @alias_entry }]
@llvm.global_dtors = appending global [3 x { i32, ptr, ptr }] [
  { i32, ptr, ptr } { i32 1, ptr @asan.module_dtor.2, ptr @asan.module_dtor.2 },
  { i32, ptr, ptr } { i32 10, ptr @dtor, ptr @dtor_alias },
  { i32, ptr, ptr } { i32 10, ptr @dtor_alias, ptr @g }]

define internal void @asan.module_ctor() comdat {
  ret void
}

define internal void @asan.module_ctor.2() comdat($asan.module_ctor) {
  ret void
}

define internal void @asan.module_dtor.2() comdat($asan.module_dtor) {
  ret void
}

define internal void @ctor() comdat($g) {
  ret void
}

define internal void @dtor() comdat($g) {
  ret void
}

; Alias as associated global: group comes from the aliasee's COMDAT, not from
; @plain_ctor (which has no COMDAT) and not from the alias name.
define internal void @alias_target() comdat($alias_group) {
  ret void
}

define internal void @plain_ctor() {
  ret void
}

; The function bodies are in $asan.module_ctor / $asan.module_dtor / $g /
; $alias_group.
; CHECK: .section .text.asan.module_ctor,"axG",@progbits,asan.module_ctor,comdat
; CHECK: .section .text.asan.module_ctor.2,"axG",@progbits,asan.module_ctor,comdat
; CHECK: .section .text.asan.module_dtor.2,"axG",@progbits,asan.module_dtor,comdat
; CHECK: .section .text.ctor,"axG",@progbits,g,comdat
; CHECK: .section .text.dtor,"axG",@progbits,g,comdat
; CHECK: .section .text.alias_target,"axG",@progbits,alias_group,comdat

; Renamed associated global: symbol name ends in .2, group is asan.module_ctor.
; CHECK-NOT: .section .init_array
; CHECK:      .section .init_array.1,"awG",@init_array,asan.module_ctor,comdat{{$}}
; CHECK-NEXT: .p2align 3, 0x0
; CHECK-NEXT: .quad asan.module_ctor
; CHECK-NEXT: .quad asan.module_ctor.2

; GV != S.Func, and GlobalAlias associated globals resolving to $g.
; CHECK:      .section .init_array.10,"awG",@init_array,g,comdat{{$}}
; CHECK-NEXT: .p2align 3, 0x0
; CHECK-NEXT: .quad ctor
; CHECK-NEXT: .quad ctor
; CHECK-NEXT: .quad ctor_alias

; GlobalAlias associated global resolving to $alias_group.
; CHECK:      .section .init_array.20,"awG",@init_array,alias_group,comdat{{$}}
; CHECK-NEXT: .p2align 3, 0x0
; CHECK-NEXT: .quad plain_ctor
; CHECK-NOT:  .section .init_array

; CHECK:      .section .fini_array.1,"awG",@fini_array,asan.module_dtor,comdat{{$}}
; CHECK-NEXT: .p2align 3, 0x0
; CHECK-NEXT: .quad asan.module_dtor.2

; CHECK:      .section .fini_array.10,"awG",@fini_array,g,comdat{{$}}
; CHECK-NEXT: .p2align 3, 0x0
; CHECK-NEXT: .quad dtor
; CHECK-NEXT: .quad dtor_alias
; CHECK-NOT:  .section .fini_array
