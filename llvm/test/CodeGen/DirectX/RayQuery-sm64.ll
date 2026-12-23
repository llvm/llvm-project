; RUN: not opt -S -dxil-op-lower %s 2>&1 | FileCheck %s

; Ray queries require shader model 6.5.
target triple = "dxil-pc-shadermodel6.4-compute"

; CHECK: error: {{.*}}in function main{{.*}}: Cannot create AllocateRayQuery operation: No valid stage for DXIL version 1.4
define void @main() #0 {
  %q = call i32 @llvm.dx.rayquery.allocate(i32 0)
  ret void
}

attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="1,1,1" }
