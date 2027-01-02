; RUN: not llvm-as -disable-output %s 2>&1 | FileCheck %s

%S = type { i32, i32 }

define void @too_many_indices(ptr %src) {
entry:
; CHECK:      Invalid index for structured gep
; CHECK-NEXT: %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype(%S) %src, i32 0, i32 0)
; CHECK-NEXT: i32 0
  %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype(%S) %src, i32 0, i32 0)
  ret void
}

define void @out_of_bounds_struct_access(ptr %src) {
entry:
; CHECK:      Invalid index for structured gep
; CHECK-NEXT: %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype(%S) %src, i32 2)
; CHECK-NEXT: i32 2
  %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype(%S) %src, i32 2)
  ret void
}

define void @dynamic_index_struct(ptr %src, i32 %index) {
entry:
; CHECK:      Invalid index for structured gep
; CHECK-NEXT: %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype(%S) %src, i32 %index)
; CHECK-NEXT: i32 %index
  %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype(%S) %src, i32 %index)
  ret void
}

define void @non_integer_operand(ptr %src) {
entry:
; CHECK:      Invalid index for structured gep
; CHECK-NEXT: %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype([2 x i32]) %src, float 1.000000e+00)
; CHECK-NEXT: float 1.000000e+00
  %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype([2 x i32]) %src, float 1.0)
  ret void
}

define void @i64_struct_index(ptr %src) {
; CHECK:      Invalid index for structured gep
; CHECK-NEXT: %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype({ i32, i32 }) %src, i64 0)
; CHECK-NEXT: i64
  %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr elementtype({ i32, i32 }) %src, i64 0)
  ret void
}

define void @missing_attribute(ptr %src) {
entry:
; CHECK:      Intrinsic first parameter is missing an ElementType attribute
; CHECK-NEXT: %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr %src, i32 0)
; CHECK-NEXT: ptr %src
  %ptr = call ptr (ptr, ...) @llvm.structured.gep.p0(ptr %src, i32 0)
  ret void
}

define void @amdgpu_stridemark_offset_in_structured_gep(ptr addrspace(9) %src) {
entry:
; CHECK:      Invalid index for structured gep
; CHECK-NEXT: %ptr = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark")]) %src, i32 0, i32 0)
; CHECK-NEXT: i32 0
  %ptr = call ptr addrspace(9) (ptr addrspace(9), ...) @llvm.structured.gep.p9(ptr addrspace(9) elementtype([0 x target("amdgpu.stridemark")]) %src, i32 0, i32 0)
  ret void
}
