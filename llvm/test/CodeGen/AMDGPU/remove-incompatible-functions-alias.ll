; RUN: llc -mtriple=amdgpu9.06 -stop-after=amdgpu-remove-incompatible-functions < %s | FileCheck %s
; RUN: llc -enable-new-pm -mtriple=amdgpu9.06 -stop-after=amdgpu-remove-incompatible-functions < %s | FileCheck %s
; RUN: llc -mtriple=amdgpu9.06 -filetype=null < %s

; Aliases of a removed function are removed with it.

; CHECK: @refs = global [4 x ptr] [ptr null, ptr null, ptr null, ptr @kept_alias]
; CHECK-NOT: @removed
; CHECK: @kept_alias = alias void (), ptr @kept
; CHECK-NOT: @removed

@refs = global [4 x ptr] [ptr @removed_alias_of_later_alias, ptr @removed_alias, ptr @removed_alias_of_alias, ptr @kept_alias]

@removed_alias_of_later_alias = alias void (), ptr @removed_alias
@removed_alias = hidden alias void (), ptr @removed
@removed_alias_of_alias = alias void (), ptr @removed_alias
@kept_alias = alias void (), ptr @kept

define void @removed() #0 {
  ret void
}

define void @kept() {
  ret void
}

attributes #0 = { "target-features"="+gfx11-insts" }
