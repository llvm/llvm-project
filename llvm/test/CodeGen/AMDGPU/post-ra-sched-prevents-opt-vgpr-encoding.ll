; REQUIRES: asserts
; RUN: llc -mtriple=amdgpu12.50 -debug-only=amdgpu-optimize-vgpr-encoding -o /dev/null %s 2>&1 | FileCheck --check-prefix=DEFAULT %s
; RUN: llc -enable-new-pm -mtriple=amdgpu12.50 -debug-only=amdgpu-optimize-vgpr-encoding -o /dev/null %s 2>&1 | FileCheck --check-prefix=DEFAULT %s
; RUN: llc -mtriple=amdgpu12.50 -amdgpu-sched-strategy=coexec -debug-only=amdgpu-optimize-vgpr-encoding -o /dev/null %s 2>&1 | FileCheck --check-prefix=COEXEC %s
; RUN: llc -enable-new-pm -mtriple=amdgpu12.50 -amdgpu-sched-strategy=coexec -debug-only=amdgpu-optimize-vgpr-encoding -o /dev/null %s 2>&1 | FileCheck --check-prefix=COEXEC %s
; RUN: llc -mtriple=amdgpu12.50 -disable-post-ra -debug-only=amdgpu-optimize-vgpr-encoding -o /dev/null %s 2>&1 | FileCheck --check-prefix=NOPOSTRA %s
; RUN: llc -enable-new-pm -mtriple=amdgpu12.50 -disable-post-ra -debug-only=amdgpu-optimize-vgpr-encoding -o /dev/null %s 2>&1 | FileCheck --check-prefix=NOPOSTRA %s

; AMDGPUOptimizeVGPREncoding only runs on functions whose instructions are not
; re-scheduled by the post-RA machine scheduler. When the post-RA machine
; scheduler is disabled (NOPOSTRA), the pass runs on all non-optnone functions.

; Post-RA scheduling enabled.
; DEFAULT-NOT: *** AMDGPUOptimizeVGPREncoding on default ***
; COEXEC: *** AMDGPUOptimizeVGPREncoding on default ***
; NOPOSTRA: *** AMDGPUOptimizeVGPREncoding on default ***
define float @default(float %a, float %b) {
  %r = fadd float %a, %b
  ret float %r
}

; Post-RA scheduler is a no-op.
; DEFAULT: *** AMDGPUOptimizeVGPREncoding on post_sched_nop ***
; COEXEC: *** AMDGPUOptimizeVGPREncoding on post_sched_nop ***
; NOPOSTRA: *** AMDGPUOptimizeVGPREncoding on post_sched_nop ***
define float @post_sched_nop(float %a, float %b) #0 {
  %r = fadd float %a, %b
  ret float %r
}

; The coexec scheduling strategy implies a no-op post-RA scheduler.
; DEFAULT: *** AMDGPUOptimizeVGPREncoding on sched_coexec ***
; COEXEC: *** AMDGPUOptimizeVGPREncoding on sched_coexec ***
; NOPOSTRA: *** AMDGPUOptimizeVGPREncoding on sched_coexec ***
define float @sched_coexec(float %a, float %b) #1 {
  %r = fadd float %a, %b
  ret float %r
}

; The post-RA scheduler is explicitly requested and overrides the coexec
; strategy.
; DEFAULT-NOT: *** AMDGPUOptimizeVGPREncoding on post_sched_default ***
; COEXEC-NOT: *** AMDGPUOptimizeVGPREncoding on post_sched_default ***
; NOPOSTRA: *** AMDGPUOptimizeVGPREncoding on post_sched_default ***
define float @post_sched_default(float %a, float %b) #2 {
  %r = fadd float %a, %b
  ret float %r
}

; Neither the post-RA scheduler nor this pass run on optnone functions.
; DEFAULT-NOT: *** AMDGPUOptimizeVGPREncoding on optnone ***
; COEXEC-NOT: *** AMDGPUOptimizeVGPREncoding on optnone ***
; NOPOSTRA-NOT: *** AMDGPUOptimizeVGPREncoding on optnone ***
define float @optnone(float %a, float %b) #3 {
  %r = fadd float %a, %b
  ret float %r
}

attributes #0 = { "amdgpu-post-sched-strategy"="nop" }
attributes #1 = { "amdgpu-sched-strategy"="coexec" }
attributes #2 = { "amdgpu-sched-strategy"="coexec" "amdgpu-post-sched-strategy"="default" }
attributes #3 = { noinline optnone }
