; REQUIRES: x86-registered-target, arm-registered-target
; RUN: opt -S -passes=declare-runtime-libcalls -mtriple=x86_64-unknown-linux-gnu < %s | FileCheck -check-prefixes=CHECK,DEFAULT %s
; RUN: opt -S -passes='declare-runtime-libcalls<all>' -mtriple=x86_64-unknown-linux-gnu < %s | FileCheck -check-prefixes=CHECK,ALL %s
; RUN: opt -S -passes='declare-runtime-libcalls<all>' -mtriple=armv7-unknown-linux-gnueabihf < %s | FileCheck -check-prefix=ARM %s
; RUN: opt -S -passes='declare-runtime-libcalls<all>' -mtriple=x86_64-apple-macos10.9 < %s | FileCheck -check-prefix=DARWIN %s
; RUN: opt -disable-output -passes='declare-runtime-libcalls<all>' -print-pipeline-passes < %s | FileCheck -check-prefix=PIPELINE %s
; RUN: not opt -disable-output -passes='declare-runtime-libcalls<unknown>' < %s 2>&1 | FileCheck -check-prefix=ERR %s

; Functions which are not emittable are only declared with the all option.

; CHECK: declare ptr @memcpy(
; DEFAULT-NOT: @access(
; DEFAULT-NOT: @asinh(
; ALL: declare noundef i32 @access(ptr noundef readonly captures(none), i32 noundef)
; ALL: declare double @asinh(double)
; ALL: declare x86_fp80 @fabsl(x86_fp80)

; Functions which are not emittable use the default calling convention.

; ARM: declare arm_aapcs_vfpcc ptr @memcpy(
; ARM: declare arm_aapcs_vfpcc noundef i32 @access(ptr noundef readonly captures(none), i32 noundef)

; DARWIN: declare double @__cospi(double)
; DARWIN: declare float @__cospif(float)
; DARWIN: declare { double, double } @__sincospi_stret(double)
; DARWIN: declare <2 x float> @__sincospif_stret(float)
; DARWIN: declare double @__sinpi(double)
; DARWIN: declare float @__sinpif(float)

; PIPELINE: declare-runtime-libcalls<all>

; ERR: invalid DeclareRuntimeLibcallsPass pass parameter 'unknown'
