; RUN: llc -mtriple=x86_64-unknown-linux-gnu -filetype=obj < %s -o %t.o
; RUN: llvm-readobj --section-groups %t.o | FileCheck %s

; Check that a constructor/destructor slot is emitted in the same COMDAT
; group as the function it references, even when the function symbol was
; renamed (e.g. by LTO) while its group name was not. Otherwise the slot can
; survive while the function's section is discarded, producing "defined in
; discarded section" linker errors.

$asan.module_ctor = comdat any
$asan.module_dtor = comdat any

@llvm.global_ctors = appending global [2 x { i32, ptr, ptr }] [
  { i32, ptr, ptr } { i32 1, ptr @asan.module_ctor, ptr @asan.module_ctor },
  { i32, ptr, ptr } { i32 1, ptr @asan.module_ctor.1, ptr @asan.module_ctor.1 }]
@llvm.global_dtors = appending global [2 x { i32, ptr, ptr }] [
  { i32, ptr, ptr } { i32 1, ptr @asan.module_dtor, ptr @asan.module_dtor },
  { i32, ptr, ptr } { i32 1, ptr @asan.module_dtor.1, ptr @asan.module_dtor.1 }]

define internal void @asan.module_ctor() comdat {
  ret void
}

define internal void @asan.module_ctor.1() comdat($asan.module_ctor) {
  ret void
}

define internal void @asan.module_dtor() comdat {
  ret void
}

define internal void @asan.module_dtor.1() comdat($asan.module_dtor) {
  ret void
}

; CHECK: Signature: asan.module_ctor
; CHECK: .init_array.1
; CHECK: Signature: asan.module_dtor
; CHECK: .fini_array.1
; CHECK-NOT: Signature: asan.module_
