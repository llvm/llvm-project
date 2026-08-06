; RUN: opt -passes="print<cost-model>" -disable-output -mtriple=riscv64 \
; RUN:   -mattr=+zve32x,+zvl64b,+experimental-zvbec %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ZVBEC
; RUN: opt -passes="print<cost-model>" -disable-output -mtriple=riscv64 \
; RUN:   -mattr=+zve64x,+experimental-zvbec %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=ZVBEC-ZVE64X

define void @costs() {
; ZVBEC-LABEL: 'costs'
; ZVBEC: Cost Model: Found an estimated cost of 2 for instruction: %pext32 = call <4 x i32> @llvm.pext.v4i32
; ZVBEC: Cost Model: Found an estimated cost of 1 for instruction: %pdep32 = call <vscale x 2 x i32> @llvm.pdep.nxv2i32
; ZVBEC: Cost Model: Invalid cost for instruction: %pext64 = call <vscale x 2 x i64> @llvm.pext.nxv2i64
; ZVBEC-ZVE64X-LABEL: 'costs'
; ZVBEC-ZVE64X: Cost Model: Found an estimated cost of 2 for instruction: %pext32 = call <4 x i32> @llvm.pext.v4i32
; ZVBEC-ZVE64X: Cost Model: Found an estimated cost of 1 for instruction: %pdep32 = call <vscale x 2 x i32> @llvm.pdep.nxv2i32
; ZVBEC-ZVE64X: Cost Model: Found an estimated cost of 2 for instruction: %pext64 = call <vscale x 2 x i64> @llvm.pext.nxv2i64
; ZVBEC-ZVE64X: Cost Model: Found an estimated cost of {{[2-9]|[1-9][0-9]+}} for instruction: %pext1 = call <4 x i1> @llvm.pext.v4i1
  %pext32 = call <4 x i32> @llvm.pext.v4i32(<4 x i32> poison,
                                            <4 x i32> poison)
  %pdep32 = call <vscale x 2 x i32> @llvm.pdep.nxv2i32(
      <vscale x 2 x i32> poison, <vscale x 2 x i32> poison)
  %pext64 = call <vscale x 2 x i64> @llvm.pext.nxv2i64(
      <vscale x 2 x i64> poison, <vscale x 2 x i64> poison)
  %pext1 = call <4 x i1> @llvm.pext.v4i1(<4 x i1> poison,
                                          <4 x i1> poison)
  ret void
}

declare <4 x i32> @llvm.pext.v4i32(<4 x i32>, <4 x i32>)
declare <vscale x 2 x i32> @llvm.pdep.nxv2i32(<vscale x 2 x i32>,
                                               <vscale x 2 x i32>)
declare <vscale x 2 x i64> @llvm.pext.nxv2i64(<vscale x 2 x i64>,
                                               <vscale x 2 x i64>)
declare <4 x i1> @llvm.pext.v4i1(<4 x i1>, <4 x i1>)
