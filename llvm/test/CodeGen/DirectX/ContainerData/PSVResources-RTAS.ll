; RUN: llc %s -dx-remove-unused-resources=false --filetype=obj -o - | obj2yaml | FileCheck %s

; An acceleration structure is a raw SRV of its own kind in the container.
target triple = "dxil-unknown-shadermodel6.5-compute"

define void @main() #0 {

  ; RaytracingAccelerationStructure Scene : register(t4, space2)
; CHECK: Resources:
; CHECK:        - Type:            SRVRaw
; CHECK:          Space:           2
; CHECK:          LowerBound:      4
; CHECK:          UpperBound:      4
; CHECK:          Kind:            RTAccelerationStructure
; CHECK:          Flags:
; CHECK:            UsedByAtomic64:  false
  %as = call target("dx.RTAS")
      @llvm.dx.resource.handlefrombinding.tdx.RTASt(
          i32 2, i32 4, i32 1, i32 0, ptr null)
  ret void
}

attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
