; RUN: llc -march=hexagon -mcpu=hexagonv81 -mattr=+hmx < %s | FileCheck %s

; Test that the compiler generates code for the HMX intrinsics added in
; v81.

; Accumulator conversion to 8-bit floats.
; CHECK-LABEL: cvt_f8:
; CHECK: cvt.f8 = acc(r0)
define void @cvt_f8(i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.cvt.rs.f8(i32 %a)
  ret void
}

; Conversion result stores of 8-bit floats.
; CHECK-LABEL: mxmem_cvt_f8:
; CHECK: mxmem(r0,r1).f8 = cvt
; CHECK: mxmem(r0,r1):deep.f8 = cvt
define void @mxmem_cvt_f8(ptr %p, i32 %a) #0 {
entry:
  call void @llvm.hexagon.M8.mxmem.f8(ptr %p, i32 %a)
  call void @llvm.hexagon.M8.mxmem.deep.f8(ptr %p, i32 %a)
  ret void
}

declare void @llvm.hexagon.M8.cvt.rs.f8(i32)
declare void @llvm.hexagon.M8.mxmem.deep.f8(ptr, i32)
declare void @llvm.hexagon.M8.mxmem.f8(ptr, i32)

attributes #0 = { nounwind }
