; RUN: llc -mtriple=riscv64 -mattr=+v -stop-after=finalize-isel %s -o - | FileCheck %s

; Check the memory operand alignment of VP memory intrinsics without an align
; attribute on the pointer argument.

; CHECK-LABEL: name: vpload
; CHECK: PseudoVLE32_V_M1_MASK {{.*}} :: (load unknown-size from %ir.ptr, align 8)
define <vscale x 2 x i32> @vpload(ptr %ptr, <vscale x 2 x i1> %m, i32 zeroext %evl) {
  %load = call <vscale x 2 x i32> @llvm.vp.load.nxv2i32.p0(ptr %ptr, <vscale x 2 x i1> %m, i32 %evl)
  ret <vscale x 2 x i32> %load
}

; CHECK-LABEL: name: vpload_ff
; CHECK: PseudoVLE32FF_V_M1_MASK {{.*}} :: (load unknown-size from %ir.ptr, align 8)
define { <vscale x 2 x i32>, i32 } @vpload_ff(ptr %ptr, <vscale x 2 x i1> %m, i32 zeroext %evl) {
  %load = call { <vscale x 2 x i32>, i32 } @llvm.vp.load.ff.nxv2i32.p0(ptr %ptr, <vscale x 2 x i1> %m, i32 %evl)
  ret { <vscale x 2 x i32>, i32 } %load
}

; CHECK-LABEL: name: vpstore
; CHECK: PseudoVSE32_V_M1_MASK {{.*}} :: (store unknown-size into %ir.ptr, align 8)
define void @vpstore(<vscale x 2 x i32> %val, ptr %ptr, <vscale x 2 x i1> %m, i32 zeroext %evl) {
  call void @llvm.vp.store.nxv2i32.p0(<vscale x 2 x i32> %val, ptr %ptr, <vscale x 2 x i1> %m, i32 %evl)
  ret void
}

; CHECK-LABEL: name: vpgather
; CHECK: PseudoVLUXEI64_V_M2_M1_MASK {{.*}} :: (load unknown-size, align 4)
define <vscale x 2 x i32> @vpgather(<vscale x 2 x ptr> %ptrs, <vscale x 2 x i1> %m, i32 zeroext %evl) {
  %v = call <vscale x 2 x i32> @llvm.vp.gather.nxv2i32.nxv2p0(<vscale x 2 x ptr> %ptrs, <vscale x 2 x i1> %m, i32 %evl)
  ret <vscale x 2 x i32> %v
}

; CHECK-LABEL: name: vpscatter
; CHECK: PseudoVSOXEI64_V_M2_M1_MASK {{.*}} :: (store unknown-size, align 4)
define void @vpscatter(<vscale x 2 x i32> %val, <vscale x 2 x ptr> %ptrs, <vscale x 2 x i1> %m, i32 zeroext %evl) {
  call void @llvm.vp.scatter.nxv2i32.nxv2p0(<vscale x 2 x i32> %val, <vscale x 2 x ptr> %ptrs, <vscale x 2 x i1> %m, i32 %evl)
  ret void
}
