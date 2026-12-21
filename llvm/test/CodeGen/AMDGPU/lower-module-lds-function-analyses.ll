; RUN: opt -mtriple=amdgpu-amd-amdhsa -passes='function(require<target-lib-info>,require<domtree>),amdgpu-lower-module-lds,function(require<target-lib-info>,require<domtree>)' -debug-pass-manager -verify-analysis-invalidation=0 -disable-output %s 2>&1 | FileCheck %s

; The function analyses are not all cleared, so TargetLibraryInfo is not
; recomputed, and the dominator tree is preserved.

; CHECK: Running analysis: {{.*}}TargetLibraryAnalysis on kernel
; CHECK: Running analysis: {{.*}}DominatorTreeAnalysis on kernel
; CHECK-NEXT: Running pass: {{.*}}AMDGPULowerModuleLDSPass on [module]
; CHECK-NEXT: Running pass: RequireAnalysisPass<{{.*}}TargetLibraryAnalysis{{.*}}> on kernel
; CHECK-NEXT: Running pass: RequireAnalysisPass<{{.*}}DominatorTreeAnalysis{{.*}}> on kernel
; CHECK-NEXT: Running pass: {{.*}}VerifierPass on [module]

@lds = internal addrspace(3) global i32 poison

define amdgpu_kernel void @kernel() {
  store i32 0, ptr addrspace(3) @lds
  ret void
}
