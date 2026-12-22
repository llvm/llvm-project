; RUN: llc -mtriple=hexagon < %s | FileCheck %s
; RUN: llc -mtriple=hexagon -mcpu=hexagonv5 < %s | FileCheck %s --check-prefix=V5
; Validate that vector shuffles on v2i32/v2f32 lower to a transfer, a combine,
; or a rotate (word swap).

; CHECK-LABEL: shuffle_v2i32_02
; CHECK: r1 = r2
define <2 x i32> @shuffle_v2i32_02(<2 x i32> %a, <2 x i32> %b) {
  %s = shufflevector <2 x i32> %a, <2 x i32> %b, <2 x i32> <i32 0, i32 2>
  ret <2 x i32> %s
}

; CHECK-LABEL: shuffle_v2i32_13
; CHECK: combine
define <2 x i32> @shuffle_v2i32_13(<2 x i32> %a, <2 x i32> %b) {
  %s = shufflevector <2 x i32> %a, <2 x i32> %b, <2 x i32> <i32 1, i32 3>
  ret <2 x i32> %s
}

; CHECK-LABEL: shuffle_v2f32_02
; CHECK-DAG: r1 = r2
define <2 x float> @shuffle_v2f32_02(<2 x float> %a, <2 x float> %b) {
  %s = shufflevector <2 x float> %a, <2 x float> %b, <2 x i32> <i32 0, i32 2>
  ret <2 x float> %s
}

; CHECK-LABEL: shuffle_v2f32_13
; CHECK: combine
define <2 x float> @shuffle_v2f32_13(<2 x float> %a, <2 x float> %b) {
  %s = shufflevector <2 x float> %a, <2 x float> %b, <2 x i32> <i32 1, i32 3>
  ret <2 x float> %s
}

; CHECK-LABEL: swap_v2f32
; CHECK: rol({{.*}},#32)
; CHECK-NOT: combine
define <2 x float> @swap_v2f32(<2 x float> %a) {
  %s = shufflevector <2 x float> %a, <2 x float> poison, <2 x i32> <i32 1, i32 0>
  ret <2 x float> %s
}

; CHECK-LABEL: swap_v2i32
; CHECK: rol({{.*}},#32)
; CHECK-NOT: combine
define <2 x i32> @swap_v2i32(<2 x i32> %a) {
  %s = shufflevector <2 x i32> %a, <2 x i32> poison, <2 x i32> <i32 1, i32 0>
  ret <2 x i32> %s
}

; Before V60 there is no 64-bit rotate; swap the words with a combine.
; V5-LABEL: swap_v2f32
; V5: combine(r0,r1)
; V5-LABEL: swap_v2i32
; V5: combine(r0,r1)
