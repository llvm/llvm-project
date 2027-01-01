; RUN: llc -mtriple=aarch64-none-linux-gnu < %s -mattr=+neon | FileCheck %s

define <4 x i32> @test1(<4 x i32> %a) {
  %rem = srem <4 x i32> %a, <i32 7, i32 7, i32 7, i32 7>
  ret <4 x i32> %rem
; For C constant X/C is simplified to X-X/C*C. The X/C division is lowered
; to MULHS due the simplification by multiplying by a magic number
; (TargetLowering::BuildSDIV).
; CHECK-LABEL: test1:
; CHECK: sqdmulh [[SQDMULH:(v[0-9]+.4s)]], v0.4s, {{v[0-9]+.4s}}
; CHECK: ssra    [[SSRA:(v[0-9]+.4s)]], [[SQDMULH]], #1
; CHECK: sshr    [[SSHR:(v[0-9]+.4s)]], [[SSRA]], #2
; CHECK: usra    [[SSHR]], [[SSRA]], #31
; CHECK: mls     v0.4s, [[SSHR]], {{v[0-9]+.4s}}
}
