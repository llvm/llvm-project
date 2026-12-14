; RUN: not llc -global-isel=0 -mtriple=amdgpu9.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT1-OR-DOT8,NODOT2,NODOT7,NODOT9,NODOT10,NODOT11,NODOT12
; RUN: not llc -global-isel=1 -mtriple=amdgpu9.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT1-OR-DOT8,NODOT2,NODOT7,NODOT9,NODOT10,NODOT11,NODOT12
; RUN: not llc -global-isel=0 -mtriple=amdgpu9.50 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT9,NODOT11
; RUN: not llc -global-isel=1 -mtriple=amdgpu9.50 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT9,NODOT11
; RUN: not llc -global-isel=0 -mtriple=amdgpu11.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT2,NODOT11
; RUN: not llc -global-isel=1 -mtriple=amdgpu11.00 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT2,NODOT11
; RUN: not llc -global-isel=0 -mtriple=amdgpu12.50 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT2,NODOT9,NODOT10,NODOT11,NODOT12
; RUN: not llc -global-isel=1 -mtriple=amdgpu12.50 -filetype=null < %s 2>&1 | FileCheck %s --implicit-check-not=error: --check-prefixes=NODOT2,NODOT9,NODOT10,NODOT11,NODOT12

; NODOT10: error: {{.*}}in function @fdot2 {{.*}}: llvm.amdgcn.fdot2 requires target feature 'dot10-insts'
define float @fdot2(<2 x half> %a, <2 x half> %b, float %c) {
  %dot = call float @llvm.amdgcn.fdot2(<2 x half> %a, <2 x half> %b, float %c, i1 false)
  ret float %dot
}

; NODOT9: error: {{.*}}in function @fdot2_f16_f16 {{.*}}: llvm.amdgcn.fdot2.f16.f16 requires target feature 'dot9-insts'
define half @fdot2_f16_f16(<2 x half> %a, <2 x half> %b, half %c) {
  %dot = call half @llvm.amdgcn.fdot2.f16.f16(<2 x half> %a, <2 x half> %b, half %c)
  ret half %dot
}

; NODOT9: error: {{.*}}in function @fdot2_bf16_bf16 {{.*}}: llvm.amdgcn.fdot2.bf16.bf16 requires target feature 'dot9-insts'
define bfloat @fdot2_bf16_bf16(<2 x bfloat> %a, <2 x bfloat> %b, bfloat %c) {
  %dot = call bfloat @llvm.amdgcn.fdot2.bf16.bf16(<2 x bfloat> %a, <2 x bfloat> %b, bfloat %c)
  ret bfloat %dot
}

; NODOT12: error: {{.*}}in function @fdot2_f32_bf16 {{.*}}: llvm.amdgcn.fdot2.f32.bf16 requires target feature 'dot12-insts'
define float @fdot2_f32_bf16(<2 x bfloat> %a, <2 x bfloat> %b, float %c) {
  %dot = call float @llvm.amdgcn.fdot2.f32.bf16(<2 x bfloat> %a, <2 x bfloat> %b, float %c, i1 false)
  ret float %dot
}

; NODOT2: error: {{.*}}in function @sdot2 {{.*}}: llvm.amdgcn.sdot2 requires target feature 'dot2-insts'
define i32 @sdot2(<2 x i16> %a, <2 x i16> %b, i32 %c) {
  %dot = call i32 @llvm.amdgcn.sdot2(<2 x i16> %a, <2 x i16> %b, i32 %c, i1 false)
  ret i32 %dot
}

; NODOT2: error: {{.*}}in function @udot2 {{.*}}: llvm.amdgcn.udot2 requires target feature 'dot2-insts'
define i32 @udot2(<2 x i16> %a, <2 x i16> %b, i32 %c) {
  %dot = call i32 @llvm.amdgcn.udot2(<2 x i16> %a, <2 x i16> %b, i32 %c, i1 false)
  ret i32 %dot
}

; NODOT1-OR-DOT8: error: {{.*}}in function @sdot4 {{.*}}: llvm.amdgcn.sdot4 requires target feature 'dot1-insts|dot8-insts'
define i32 @sdot4(i32 %a, i32 %b, i32 %c) {
  %dot = call i32 @llvm.amdgcn.sdot4(i32 %a, i32 %b, i32 %c, i1 false)
  ret i32 %dot
}

; NODOT7: error: {{.*}}in function @udot4 {{.*}}: llvm.amdgcn.udot4 requires target feature 'dot7-insts'
define i32 @udot4(i32 %a, i32 %b, i32 %c) {
  %dot = call i32 @llvm.amdgcn.udot4(i32 %a, i32 %b, i32 %c, i1 false)
  ret i32 %dot
}

; NODOT1-OR-DOT8: error: {{.*}}in function @sdot8 {{.*}}: llvm.amdgcn.sdot8 requires target feature 'dot1-insts|dot8-insts'
define i32 @sdot8(i32 %a, i32 %b, i32 %c) {
  %dot = call i32 @llvm.amdgcn.sdot8(i32 %a, i32 %b, i32 %c, i1 false)
  ret i32 %dot
}

; NODOT7: error: {{.*}}in function @udot8 {{.*}}: llvm.amdgcn.udot8 requires target feature 'dot7-insts'
define i32 @udot8(i32 %a, i32 %b, i32 %c) {
  %dot = call i32 @llvm.amdgcn.udot8(i32 %a, i32 %b, i32 %c, i1 false)
  ret i32 %dot
}

; NODOT11: error: {{.*}}in function @dot4_f32_fp8_bf8 {{.*}}: llvm.amdgcn.dot4.f32.fp8.bf8 requires target feature 'dot11-insts'
define float @dot4_f32_fp8_bf8(i32 %a, i32 %b, float %c) {
  %dot = call float @llvm.amdgcn.dot4.f32.fp8.bf8(i32 %a, i32 %b, float %c)
  ret float %dot
}

; NODOT11: error: {{.*}}in function @dot4_f32_bf8_fp8 {{.*}}: llvm.amdgcn.dot4.f32.bf8.fp8 requires target feature 'dot11-insts'
define float @dot4_f32_bf8_fp8(i32 %a, i32 %b, float %c) {
  %dot = call float @llvm.amdgcn.dot4.f32.bf8.fp8(i32 %a, i32 %b, float %c)
  ret float %dot
}

; NODOT11: error: {{.*}}in function @dot4_f32_fp8_fp8 {{.*}}: llvm.amdgcn.dot4.f32.fp8.fp8 requires target feature 'dot11-insts'
define float @dot4_f32_fp8_fp8(i32 %a, i32 %b, float %c) {
  %dot = call float @llvm.amdgcn.dot4.f32.fp8.fp8(i32 %a, i32 %b, float %c)
  ret float %dot
}

; NODOT11: error: {{.*}}in function @dot4_f32_bf8_bf8 {{.*}}: llvm.amdgcn.dot4.f32.bf8.bf8 requires target feature 'dot11-insts'
define float @dot4_f32_bf8_bf8(i32 %a, i32 %b, float %c) {
  %dot = call float @llvm.amdgcn.dot4.f32.bf8.bf8(i32 %a, i32 %b, float %c)
  ret float %dot
}
