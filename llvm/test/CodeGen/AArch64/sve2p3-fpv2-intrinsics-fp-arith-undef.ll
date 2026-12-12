; RUN: llc -mattr=+sme2p3,+fpv2 -force-streaming < %s | FileCheck %s
; RUN: llc -mattr=+sve,+sme2p3,+fpv2 -force-streaming-compatible < %s | FileCheck %s
; RUN: llc -mattr=+sve2p3,+fpv2 < %s | FileCheck %s

target triple = "aarch64"

; FMAXMG

define <vscale x 8 x half> @test_svmaxmg_f16_x(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm) {
; CHECK-LABEL: test_svmaxmg_f16_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxmg z0.h, p0/m, z0.h, z1.h
; CHECK-NEXT:    ret
  %res = call <vscale x 8 x half> @llvm.aarch64.sve.fmaxmg.u.nxv8f16(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm)
  ret <vscale x 8 x half> %res
}

define <vscale x 4 x float> @test_svmaxmg_f32_x(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm) {
; CHECK-LABEL: test_svmaxmg_f32_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxmg z0.s, p0/m, z0.s, z1.s
; CHECK-NEXT:    ret
  %res = call <vscale x 4 x float> @llvm.aarch64.sve.fmaxmg.u.nxv4f32(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm)
  ret <vscale x 4 x float> %res
}

define <vscale x 2 x double> @test_svmaxmg_f64_x(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm) {
; CHECK-LABEL: test_svmaxmg_f64_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxmg z0.d, p0/m, z0.d, z1.d
; CHECK-NEXT:    ret
  %res = call <vscale x 2 x double> @llvm.aarch64.sve.fmaxmg.u.nxv2f64(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm)
  ret <vscale x 2 x double> %res
}

; FMAXINM

define <vscale x 8 x half> @test_svmaxinm_f16_x(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm) {
; CHECK-LABEL: test_svmaxinm_f16_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxinm z0.h, p0/m, z0.h, z1.h
; CHECK-NEXT:    ret
  %res = call <vscale x 8 x half> @llvm.aarch64.sve.fmaxinm.u.nxv8f16(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm)
  ret <vscale x 8 x half> %res
}

define <vscale x 4 x float> @test_svmaxinm_f32_x(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm) {
; CHECK-LABEL: test_svmaxinm_f32_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxinm z0.s, p0/m, z0.s, z1.s
; CHECK-NEXT:    ret
  %res = call <vscale x 4 x float> @llvm.aarch64.sve.fmaxinm.u.nxv4f32(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm)
  ret <vscale x 4 x float> %res
}

define <vscale x 2 x double> @test_svmaxinm_f64_x(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm) {
; CHECK-LABEL: test_svmaxinm_f64_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxinm z0.d, p0/m, z0.d, z1.d
; CHECK-NEXT:    ret
  %res = call <vscale x 2 x double> @llvm.aarch64.sve.fmaxinm.u.nxv2f64(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm)
  ret <vscale x 2 x double> %res
}

; FMAXMGINM

define <vscale x 8 x half> @test_svmaxmginm_f16_x(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm) {
; CHECK-LABEL: test_svmaxmginm_f16_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxmginm z0.h, p0/m, z0.h, z1.h
; CHECK-NEXT:    ret
  %res = call <vscale x 8 x half> @llvm.aarch64.sve.fmaxmginm.u.nxv8f16(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm)
  ret <vscale x 8 x half> %res
}

define <vscale x 4 x float> @test_svmaxmginm_f32_x(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm) {
; CHECK-LABEL: test_svmaxmginm_f32_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxmginm z0.s, p0/m, z0.s, z1.s
; CHECK-NEXT:    ret
  %res = call <vscale x 4 x float> @llvm.aarch64.sve.fmaxmginm.u.nxv4f32(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm)
  ret <vscale x 4 x float> %res
}

define <vscale x 2 x double> @test_svmaxmginm_f64_x(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm) {
; CHECK-LABEL: test_svmaxmginm_f64_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmaxmginm z0.d, p0/m, z0.d, z1.d
; CHECK-NEXT:    ret
  %res = call <vscale x 2 x double> @llvm.aarch64.sve.fmaxmginm.u.nxv2f64(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm)
  ret <vscale x 2 x double> %res
}

; FMINMG

define <vscale x 8 x half> @test_svminmg_f16_x(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm) {
; CHECK-LABEL: test_svminmg_f16_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fminmg z0.h, p0/m, z0.h, z1.h
; CHECK-NEXT:    ret
  %res = call <vscale x 8 x half> @llvm.aarch64.sve.fminmg.u.nxv8f16(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm)
  ret <vscale x 8 x half> %res
}

define <vscale x 4 x float> @test_svminmg_f32_x(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm) {
; CHECK-LABEL: test_svminmg_f32_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fminmg z0.s, p0/m, z0.s, z1.s
; CHECK-NEXT:    ret
  %res = call <vscale x 4 x float> @llvm.aarch64.sve.fminmg.u.nxv4f32(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm)
  ret <vscale x 4 x float> %res
}

define <vscale x 2 x double> @test_svminmg_f64_x(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm) {
; CHECK-LABEL: test_svminmg_f64_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fminmg z0.d, p0/m, z0.d, z1.d
; CHECK-NEXT:    ret
  %res = call <vscale x 2 x double> @llvm.aarch64.sve.fminmg.u.nxv2f64(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm)
  ret <vscale x 2 x double> %res
}

; FMININM

define <vscale x 8 x half> @test_svmininm_f16_x(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm) {
; CHECK-LABEL: test_svmininm_f16_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmininm z0.h, p0/m, z0.h, z1.h
; CHECK-NEXT:    ret
  %res = call <vscale x 8 x half> @llvm.aarch64.sve.fmininm.u.nxv8f16(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm)
  ret <vscale x 8 x half> %res
}

define <vscale x 4 x float> @test_svmininm_f32_x(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm) {
; CHECK-LABEL: test_svmininm_f32_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmininm z0.s, p0/m, z0.s, z1.s
; CHECK-NEXT:    ret
  %res = call <vscale x 4 x float> @llvm.aarch64.sve.fmininm.u.nxv4f32(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm)
  ret <vscale x 4 x float> %res
}

define <vscale x 2 x double> @test_svmininm_f64_x(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm) {
; CHECK-LABEL: test_svmininm_f64_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fmininm z0.d, p0/m, z0.d, z1.d
; CHECK-NEXT:    ret
  %res = call <vscale x 2 x double> @llvm.aarch64.sve.fmininm.u.nxv2f64(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm)
  ret <vscale x 2 x double> %res
}

; FMINMGINM

define <vscale x 8 x half> @test_svminmginm_f16_x(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm) {
; CHECK-LABEL: test_svminmginm_f16_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fminmginm z0.h, p0/m, z0.h, z1.h
; CHECK-NEXT:    ret
  %res = call <vscale x 8 x half> @llvm.aarch64.sve.fminmginm.u.nxv8f16(<vscale x 8 x i1> %pg, <vscale x 8 x half> %zn, <vscale x 8 x half> %zm)
  ret <vscale x 8 x half> %res
}

define <vscale x 4 x float> @test_svminmginm_f32_x(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm) {
; CHECK-LABEL: test_svminmginm_f32_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fminmginm z0.s, p0/m, z0.s, z1.s
; CHECK-NEXT:    ret
  %res = call <vscale x 4 x float> @llvm.aarch64.sve.fminmginm.u.nxv4f32(<vscale x 4 x i1> %pg, <vscale x 4 x float> %zn, <vscale x 4 x float> %zm)
  ret <vscale x 4 x float> %res
}

define <vscale x 2 x double> @test_svminmginm_f64_x(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm) {
; CHECK-LABEL: test_svminmginm_f64_x:
; CHECK:       // %bb.0:
; CHECK-NEXT:    fminmginm z0.d, p0/m, z0.d, z1.d
; CHECK-NEXT:    ret
  %res = call <vscale x 2 x double> @llvm.aarch64.sve.fminmginm.u.nxv2f64(<vscale x 2 x i1> %pg, <vscale x 2 x double> %zn, <vscale x 2 x double> %zm)
  ret <vscale x 2 x double> %res
}
