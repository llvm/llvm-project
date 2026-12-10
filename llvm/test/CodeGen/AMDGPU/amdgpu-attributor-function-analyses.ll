; RUN: opt -mtriple=amdgpu-amd-amdhsa -passes='function(require<domtree>,require<target-lib-info>),amdgpu-attributor,function(require<target-lib-info>)' -debug-pass-manager -verify-analysis-invalidation=0 -disable-output %s 2>&1 | FileCheck %s

; The analyses of the deleted function are cleared, and the analyses of the
; other functions are invalidated individually instead of all being cleared,
; so TargetLibraryInfo is not recomputed.

; CHECK: Running pass: AMDGPUAttributorPass on [module]
; CHECK-NEXT: Clearing all analysis results for: dead{{$}}
; CHECK-NEXT: Invalidating analysis: DominatorTreeAnalysis on kernel{{$}}
; CHECK-NEXT: Running pass: RequireAnalysisPass<{{.*}}TargetLibraryAnalysis{{.*}}> on kernel
; CHECK-NEXT: Running pass: VerifierPass on [module]

define internal void @dead() {
  ret void
}

define amdgpu_kernel void @kernel() {
  ret void
}
