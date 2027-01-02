; RUN: llc -mtriple=hexagon -mattr=+hvxv68,+hvx-length64b < %s | FileCheck %s --check-prefix=HVX64
; RUN: llc -mtriple=hexagon -mattr=+hvxv68,+hvx-length128b < %s | FileCheck %s --check-prefix=HVX128


; HVX64-LABEL: insert_v4i1_into_v64i1:
; HVX64: {{q[0-3]}} = vsetq({{r[0-9]+}})
; HVX64: {{v[0-9]+}} = vmux({{q[0-3]}},{{v[0-9]+}},{{v[0-9]+}})
; HVX128-LABEL: insert_v4i1_into_v64i1:
; HVX128: {{q[0-3]}} = vsetq({{r[0-9]+}})
; HVX128: {{v[0-9]+}} = vmux({{q[0-3]}},{{v[0-9]+}},{{v[0-9]+}})
define <64 x i1> @insert_v4i1_into_v64i1(<64 x i1> %base, <4 x i1> %small) {
  %result = call <64 x i1> @llvm.vector.insert.v64i1.v4i1(<64 x i1> %base, <4 x i1> %small, i64 0)
  ret <64 x i1> %result
}

; HVX64-LABEL: insert_v2i1_into_v64i1:
; HVX64: {{q[0-3]}} = vsetq({{r[0-9]+}})
; HVX64: {{v[0-9]+}} = vmux({{q[0-3]}},{{v[0-9]+}},{{v[0-9]+}})
; HVX128-LABEL: insert_v2i1_into_v64i1:
; HVX128: {{q[0-3]}} = vsetq({{r[0-9]+}})
; HVX128: {{v[0-9]+}} = vmux({{q[0-3]}},{{v[0-9]+}},{{v[0-9]+}})
define <64 x i1> @insert_v2i1_into_v64i1(<64 x i1> %base, <2 x i1> %small) {
  %result = call <64 x i1> @llvm.vector.insert.v64i1.v2i1(<64 x i1> %base, <2 x i1> %small, i64 0)
  ret <64 x i1> %result
}

declare <64 x i1> @llvm.vector.insert.v64i1.v4i1(<64 x i1>, <4 x i1>, i64)
declare <64 x i1> @llvm.vector.insert.v64i1.v2i1(<64 x i1>, <2 x i1>, i64)
