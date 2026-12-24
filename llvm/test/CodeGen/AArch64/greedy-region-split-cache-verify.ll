; REQUIRES: asserts
; RUN: llc -filetype=null -verify-region-split-cache -stats -stats-json < %S/greedy-region-split-equivalence.ll 2>&1 | FileCheck %s
; RUN: llc -filetype=null -verify-region-split-cache=false -stats -stats-json < %S/greedy-region-split-equivalence.ll 2>&1 | FileCheck %s --check-prefix=OFF
;
; Verify that recomputation is exercised, rather than only testing that the
; option is accepted. The companion test also checks the unchanged assembly.
; CHECK: "regalloc.NumRegionSplitCacheSemanticVerified": {{[1-9][0-9]*}}
; CHECK: "regalloc.NumRegionSplitCacheVerified": {{[1-9][0-9]*}}
;
; OFF: {
; OFF-NOT: regalloc.NumRegionSplitCache
; OFF: }
