; RUN: llc < %s -mtriple=x86_64-unknown-unknown -mattr=+acev1 -O0 \
; RUN:   -verify-machineinstrs | FileCheck %s \
; RUN:   --implicit-check-not=tileloadd --implicit-check-not=tilestored

; A tile PHI becomes a load from a PHI address, so 16 row moves off it.

define void @phi_tile(i32 %cond, ptr %buf, <64 x i8> %a, <64 x i8> %b) nounwind {
; CHECK-LABEL: phi_tile:
; CHECK:       %join
; CHECK:         ldtilecfg
; CHECK:         vmovups (%r{{[a-z0-9]+}}), %zmm{{[0-9]+}}
; CHECK-NEXT:    tilemovrow $0, %zmm{{[0-9]+}}, %tmm{{[0-7]}}
; CHECK:         vmovups 960(%r{{[a-z0-9]+}}), %zmm{{[0-9]+}}
; CHECK-NEXT:    tilemovrow $15, %zmm{{[0-9]+}}, %tmm{{[0-7]}}
entry:
  %c = icmp ne i32 %cond, 0
  br i1 %c, label %bb1, label %bb2

bb1:
  %t1 = call x86_amx @llvm.x86.acev1.tilezero.internal()
  br label %join

bb2:
  %z = call x86_amx @llvm.x86.acev1.tilezero.internal()
  %t2 = call x86_amx @llvm.x86.acev1.top4buud.internal(x86_amx %z, <64 x i8> %a, <64 x i8> %b)
  br label %join

join:
  %t = phi x86_amx [ %t1, %bb1 ], [ %t2, %bb2 ]
  %row = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(x86_amx %t, i32 0)
  store <16 x i32> %row, ptr %buf, align 64
  ret void
}

; Zero tile on one PHI edge feeding an outer product.
define void @phi_zero_tile(i32 %cond, ptr %buf, <64 x i8> %a, <64 x i8> %b) nounwind {
; CHECK-LABEL: phi_zero_tile:
; CHECK:       tilezero
; CHECK:       top4buud
; CHECK:       tilemovrow
  %c = icmp ne i32 %cond, 0
  br i1 %c, label %bb1, label %bb2

bb1:
  br label %join

bb2:
  %z = call x86_amx @llvm.x86.acev1.tilezero.internal()
  %t2 = call x86_amx @llvm.x86.acev1.top4buud.internal(x86_amx %z, <64 x i8> %a, <64 x i8> %b)
  %v2 = call <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx %t2)
  br label %join

join:
  %v = phi <256 x i32> [ zeroinitializer, %bb1 ], [ %v2, %bb2 ]
  %t = call x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32> %v)
  %d = call x86_amx @llvm.x86.acev1.top4buud.internal(x86_amx %t, <64 x i8> %a, <64 x i8> %b)
  %row = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(x86_amx %d, i32 0)
  store <16 x i32> %row, ptr %buf, align 64
  ret void
}

; A PHI whose incoming values are all PHIs.
define void @phi_of_phis(i32 %x, i32 %y, ptr %buf, <64 x i8> %a, <64 x i8> %b) nounwind {
; CHECK-LABEL: phi_of_phis:
; CHECK:       tilezero
; CHECK:       top4buud
; CHECK:       tilemovrow
  %c1 = icmp ne i32 %x, 0
  br i1 %c1, label %b1, label %b2

b1:
  %t1 = call x86_amx @llvm.x86.acev1.tilezero.internal()
  br label %m1

b2:
  %z = call x86_amx @llvm.x86.acev1.tilezero.internal()
  %t2 = call x86_amx @llvm.x86.acev1.top4buud.internal(x86_amx %z, <64 x i8> %a, <64 x i8> %b)
  br label %m1

m1:
  %p1 = phi x86_amx [ %t1, %b1 ], [ %t2, %b2 ]
  %c2 = icmp ne i32 %y, 0
  br i1 %c2, label %b3, label %m2

b3:
  br label %m2

m2:
  %p2 = phi x86_amx [ %p1, %m1 ], [ %p1, %b3 ]
  %row = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(x86_amx %p2, i32 0)
  store <16 x i32> %row, ptr %buf, align 64
  ret void
}

declare x86_amx @llvm.x86.acev1.tilezero.internal()
declare x86_amx @llvm.x86.acev1.top4buud.internal(x86_amx, <64 x i8>, <64 x i8>)
declare <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(x86_amx, i32)
declare <256 x i32> @llvm.x86.cast.tile.to.vector.v256i32(x86_amx)
declare x86_amx @llvm.x86.cast.vector.to.tile.v256i32(<256 x i32>)
