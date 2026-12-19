; RUN: llc -mtriple=amdgpu12.50 -disable-verify -debug-pass=Structure -o /dev/null %s 2>&1 | FileCheck --check-prefix=LEGACY %s
; RUN: llc -mtriple=amdgpu12.50 -disable-post-ra -disable-verify -debug-pass=Structure -o /dev/null %s 2>&1 | FileCheck --check-prefix=LEGACY-DISABLED %s
; RUN: llc -enable-new-pm -mtriple=amdgpu12.50 -print-pipeline-passes=tree -o /dev/null %s 2>&1 | FileCheck --check-prefix=NPM %s
; RUN: llc -enable-new-pm -mtriple=amdgpu12.50 -disable-post-ra -print-pipeline-passes=tree -o /dev/null %s 2>&1 | FileCheck --check-prefix=NPM-DISABLED %s

; -disable-post-ra removes the post-RA machine scheduler from the pipeline with
; both pass managers.

; LEGACY: PostRA Machine Instruction Scheduler
; LEGACY-DISABLED-NOT: PostRA Machine Instruction Scheduler

; NPM: si-post-ra-bundler
; NPM-NEXT: postmisched
; NPM-NEXT: block-placement

; NPM-DISABLED: si-post-ra-bundler
; NPM-DISABLED-NEXT: block-placement

define void @f() {
  ret void
}
