// RUN: mlir-opt -convert-xegpu-to-xevm -split-input-file %s | FileCheck %s --implicit-check-not='arith.{{(extui|extsi|trunci|uitofp|sitofp)}} {{.*}}xi4>' --implicit-check-not=arith.ori --implicit-check-not=xegpu.lane_shuffle


// Hoist only the i4-to-i8 part of the extension before the shuffle. Extending
// to i32 first would exceed the shuffle's 64-bit fragment limit. Starting with
// packed bytes also checks that narrow-type legalization unpacks the nibbles
// without repacking them after the shuffle.
gpu.module @test {
// CHECK-LABEL: gpu.func @unpack_shape_cast_extui
// CHECK-SAME: %[[SRC:.*]]: vector<2xi8>
gpu.func @unpack_shape_cast_extui(%a: vector<2xi8>) -> (vector<1x4xi32>, vector<4xf16>) {
  // CHECK: %[[MASK:.*]] = arith.constant dense<15> : vector<2xi8>
  // CHECK: %[[LOW:.*]] = arith.andi %[[SRC]], %[[MASK]] : vector<2xi8>
  // CHECK: %[[SHIFT:.*]] = arith.constant dense<4> : vector<2xi8>
  // CHECK: %[[HIGH:.*]] = arith.shrui %[[SRC]], %[[SHIFT]] : vector<2xi8>
  // CHECK: %[[BYTES:.*]] = vector.shuffle %[[LOW]], %[[HIGH]] [0, 2, 1, 3] : vector<2xi8>, vector<2xi8>
  // CHECK: %[[PACKED:.*]] = llvm.bitcast %[[BYTES]] : vector<4xi8> to i32
  // CHECK: %[[SHUFFLED:.*]] = xevm.bitcast_shuffle %[[PACKED]] : (i32) -> vector<4xi8>
  // CHECK: %[[SHAPED:.*]] = vector.shape_cast %[[SHUFFLED]] : vector<4xi8> to vector<1x4xi8>
  // CHECK: %[[RES:.*]] = arith.extui %[[SHAPED]] : vector<1x4xi8> to vector<1x4xi32>
  // CHECK: %[[ULOW:.*]] = arith.andi %[[SRC]], %{{.*}} : vector<2xi8>
  // CHECK: %[[UHIGH:.*]] = arith.shrui %[[SRC]], %{{.*}} : vector<2xi8>
  // CHECK: %[[UBYTES:.*]] = vector.shuffle %[[ULOW]], %[[UHIGH]] [0, 2, 1, 3] : vector<2xi8>, vector<2xi8>
  // CHECK: %[[UF:.*]] = arith.uitofp %[[UBYTES]] : vector<4xi8> to vector<4xf16>
  // CHECK: gpu.return %[[RES]], %[[UF]] : vector<1x4xi32>, vector<4xf16>
  %nibbles = vector.bitcast %a : vector<2xi8> to vector<4xi4>
  %shuffled = xegpu.lane_shuffle %nibbles unpack : vector<4xi4>
  %shaped = vector.shape_cast %shuffled : vector<4xi4> to vector<1x4xi4>
  %res = arith.extui %shaped : vector<1x4xi4> to vector<1x4xi32>
  %u = arith.uitofp %nibbles : vector<4xi4> to vector<4xf16>
  gpu.return %res, %u : vector<1x4xi32>, vector<4xf16>
}
}

// -----

// Signed widening must sign-extend each nibble before packing the byte vector,
// then preserve the signed extension from i8 to i32 after the shuffle.
gpu.module @test {
// CHECK-LABEL: gpu.func @pack_extsi
// CHECK-SAME: %[[SRC:.*]]: vector<2xi8>
gpu.func @pack_extsi(%a: vector<2xi8>) -> (vector<4xi32>, vector<4xf32>) {
  // CHECK: %[[SHIFT:.*]] = arith.constant dense<4> : vector<2xi8>
  // CHECK: %[[LEFT:.*]] = arith.shli %[[SRC]], %[[SHIFT]] : vector<2xi8>
  // CHECK: %[[LOW:.*]] = arith.shrsi %[[LEFT]], %{{.*}} : vector<2xi8>
  // CHECK: %[[HIGH:.*]] = arith.shrsi %[[SRC]], %{{.*}} : vector<2xi8>
  // CHECK: %[[BYTES:.*]] = vector.shuffle %[[LOW]], %[[HIGH]] [0, 2, 1, 3] : vector<2xi8>, vector<2xi8>
  // CHECK: %[[PACKED:.*]] = xevm.bitcast_shuffle %[[BYTES]] : (vector<4xi8>) -> i32
  // CHECK: %[[SHUFFLED:.*]] = llvm.bitcast %[[PACKED]] : i32 to vector<4xi8>
  // CHECK: %[[RES:.*]] = arith.extsi %[[SHUFFLED]] : vector<4xi8> to vector<4xi32>
  // CHECK: %[[SLEFT:.*]] = arith.shli %[[SRC]], %{{.*}} : vector<2xi8>
  // CHECK: %[[SLOW:.*]] = arith.shrsi %[[SLEFT]], %{{.*}} : vector<2xi8>
  // CHECK: %[[SHIGH:.*]] = arith.shrsi %[[SRC]], %{{.*}} : vector<2xi8>
  // CHECK: %[[SBYTES:.*]] = vector.shuffle %[[SLOW]], %[[SHIGH]] [0, 2, 1, 3] : vector<2xi8>, vector<2xi8>
  // CHECK: %[[SF:.*]] = arith.sitofp %[[SBYTES]] : vector<4xi8> to vector<4xf32>
  // CHECK: gpu.return %[[RES]], %[[SF]] : vector<4xi32>, vector<4xf32>
  %nibbles = vector.bitcast %a : vector<2xi8> to vector<4xi4>
  %shuffled = xegpu.lane_shuffle %nibbles pack : vector<4xi4>
  %res = arith.extsi %shuffled : vector<4xi4> to vector<4xi32>
  %s = arith.sitofp %nibbles : vector<4xi4> to vector<4xf32>
  gpu.return %res, %s : vector<4xi32>, vector<4xf32>
}
}

// -----

// An extension whose destination is already i8 disappears entirely.
gpu.module @test {
// CHECK-LABEL: gpu.func @unpack_extui_i8
gpu.func @unpack_extui_i8(%a: vector<2xi8>) -> vector<4xi8> {
  // CHECK: %[[PACKED:.*]] = llvm.bitcast %{{.*}} : vector<4xi8> to i32
  // CHECK: %[[RES:.*]] = xevm.bitcast_shuffle %[[PACKED]] : (i32) -> vector<4xi8>
  // CHECK-NEXT: gpu.return %[[RES]] : vector<4xi8>
  %nibbles = vector.bitcast %a : vector<2xi8> to vector<4xi4>
  %shuffled = xegpu.lane_shuffle %nibbles unpack : vector<4xi4>
  %res = arith.extui %shuffled : vector<4xi4> to vector<4xi8>
  gpu.return %res : vector<4xi8>
}
}

// -----

// The smallest supported fragment widens to 16 bits. Signed extension to i8
// needs no remaining cast either.
gpu.module @test {
// CHECK-LABEL: gpu.func @pack_two_extsi_i8
gpu.func @pack_two_extsi_i8(%a: vector<1xi8>) -> vector<2xi8> {
  // CHECK: arith.shrsi {{.*}} : vector<1xi8>
  // CHECK: %[[PACKED:.*]] = xevm.bitcast_shuffle %{{.*}} : (vector<2xi8>) -> i16
  // CHECK: %[[RES:.*]] = llvm.bitcast %[[PACKED]] : i16 to vector<2xi8>
  // CHECK-NEXT: gpu.return %[[RES]] : vector<2xi8>
  %nibbles = vector.bitcast %a : vector<1xi8> to vector<2xi4>
  %shuffled = xegpu.lane_shuffle %nibbles pack : vector<2xi4>
  %res = arith.extsi %shuffled : vector<2xi4> to vector<2xi8>
  gpu.return %res : vector<2xi8>
}
}

// -----

// Eight elements reach the byte shuffle's 64-bit limit. Hoist through a slice
// followed by a shape cast, keeping the slice and final extension after it.
gpu.module @test {
// CHECK-LABEL: gpu.func @unpack_eight_slice_shape_extui
gpu.func @unpack_eight_slice_shape_extui(%a: vector<4xi8>) -> vector<1x4xi32> {
  // CHECK: %[[PACKED:.*]] = llvm.bitcast %{{.*}} : vector<8xi8> to i64
  // CHECK: %[[SHUFFLED:.*]] = xevm.bitcast_shuffle %[[PACKED]] : (i64) -> vector<8xi8>
  // CHECK: %[[SLICE:.*]] = vector.extract_strided_slice %[[SHUFFLED]] offsets = [2], sizes = [4], strides = [1] : vector<8xi8> to vector<4xi8>
  // CHECK: %[[SHAPED:.*]] = vector.shape_cast %[[SLICE]] : vector<4xi8> to vector<1x4xi8>
  // CHECK: %[[RES:.*]] = arith.extui %[[SHAPED]] : vector<1x4xi8> to vector<1x4xi32>
  // CHECK: gpu.return %[[RES]] : vector<1x4xi32>
  %nibbles = vector.bitcast %a : vector<4xi8> to vector<8xi4>
  %shuffled = xegpu.lane_shuffle %nibbles unpack : vector<8xi4>
  %slice = vector.extract_strided_slice %shuffled offsets = [2], sizes = [4], strides = [1] : vector<8xi4> to vector<4xi4>
  %shaped = vector.shape_cast %slice : vector<4xi4> to vector<1x4xi4>
  %res = arith.extui %shaped : vector<1x4xi4> to vector<1x4xi32>
  gpu.return %res : vector<1x4xi32>
}
}

// -----

// Exercise the remaining supported movers in a single-use chain: transpose,
// vector-valued extract, and broadcast. None may force nibble repacking.
gpu.module @test {
// CHECK-LABEL: gpu.func @pack_transpose_extract_broadcast_extsi
gpu.func @pack_transpose_extract_broadcast_extsi(%a: vector<2xi8>) -> vector<3x2xi16> {
  // CHECK: %[[PACKED:.*]] = xevm.bitcast_shuffle %{{.*}} : (vector<4xi8>) -> i32
  // CHECK: %[[SHUFFLED:.*]] = llvm.bitcast %[[PACKED]] : i32 to vector<4xi8>
  // CHECK: %[[SHAPED:.*]] = vector.shape_cast %[[SHUFFLED]] : vector<4xi8> to vector<2x2xi8>
  // CHECK: %[[TRANSPOSED:.*]] = vector.transpose %[[SHAPED]], [1, 0] : vector<2x2xi8> to vector<2x2xi8>
  // CHECK: %[[ROW:.*]] = vector.extract %[[TRANSPOSED]][1] : vector<2xi8> from vector<2x2xi8>
  // CHECK: %[[BROADCAST:.*]] = vector.broadcast %[[ROW]] : vector<2xi8> to vector<3x2xi8>
  // CHECK: %[[RES:.*]] = arith.extsi %[[BROADCAST]] : vector<3x2xi8> to vector<3x2xi16>
  // CHECK: gpu.return %[[RES]] : vector<3x2xi16>
  %nibbles = vector.bitcast %a : vector<2xi8> to vector<4xi4>
  %shuffled = xegpu.lane_shuffle %nibbles pack : vector<4xi4>
  %shaped = vector.shape_cast %shuffled : vector<4xi4> to vector<2x2xi4>
  %transposed = vector.transpose %shaped, [1, 0] : vector<2x2xi4> to vector<2x2xi4>
  %row = vector.extract %transposed[1] : vector<2xi4> from vector<2x2xi4>
  %broadcast = vector.broadcast %row : vector<2xi4> to vector<3x2xi4>
  %res = arith.extsi %broadcast : vector<3x2xi4> to vector<3x2xi16>
  gpu.return %res : vector<3x2xi16>
}
}

// -----

// Distribution can split a broadcast into several slices of one shared
// shuffle. Linearization turns the one-element slices into scalar extracts.
// Widen the shared fragment once, before either representation of the fan-out.
gpu.module @test {
// CHECK-LABEL: gpu.func @unpack_shared_broadcast_extui
// CHECK: %[[WIDE:.*]] = xevm.bitcast_shuffle {{.*}} : (i32) -> vector<4xi8>
// CHECK: %[[SHAPE:.*]] = vector.shape_cast %[[WIDE]] : vector<4xi8> to vector<1x4xi8>
// CHECK: %[[SLICE0:.*]] = vector.extract_strided_slice %[[SHAPE]] offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : vector<1x4xi8> to vector<1x1xi8>
// CHECK: %[[SLICE1:.*]] = vector.extract_strided_slice %[[SHAPE]] offsets = [0, 1], sizes = [1, 1], strides = [1, 1] : vector<1x4xi8> to vector<1x1xi8>
// CHECK: vector.broadcast %[[SLICE0]] : vector<1x1xi8> to vector<1x16xi8>
// CHECK: vector.broadcast %[[SLICE1]] : vector<1x1xi8> to vector<1x16xi8>
// CHECK: arith.extui {{.*}} : vector<1x16xi8> to vector<1x16xi32>
// CHECK: arith.extui {{.*}} : vector<1x16xi8> to vector<1x16xi32>

gpu.func @unpack_shared_broadcast_extui(%a: vector<2xi8>) -> (vector<1x16xi32>, vector<1x16xi32>) {
  %nibbles = vector.bitcast %a : vector<2xi8> to vector<4xi4>
  %shuffled = xegpu.lane_shuffle %nibbles unpack : vector<4xi4>
  %shaped = vector.shape_cast %shuffled : vector<4xi4> to vector<1x4xi4>
  %slice0 = vector.extract_strided_slice %shaped offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : vector<1x4xi4> to vector<1x1xi4>
  %slice1 = vector.extract_strided_slice %shaped offsets = [0, 1], sizes = [1, 1], strides = [1, 1] : vector<1x4xi4> to vector<1x1xi4>
  %b0 = vector.broadcast %slice0 : vector<1x1xi4> to vector<1x16xi4>
  %b1 = vector.broadcast %slice1 : vector<1x1xi4> to vector<1x16xi4>
  %r0 = arith.extui %b0 : vector<1x16xi4> to vector<1x16xi32>
  %r1 = arith.extui %b1 : vector<1x16xi4> to vector<1x16xi32>
  gpu.return %r0, %r1 : vector<1x16xi32>, vector<1x16xi32>
}
}

// -----

// Compatible extensions with different destination widths share one widened
// shuffle. One extension can disappear without invalidating the other.
gpu.module @test {
// CHECK-LABEL: gpu.func @pack_shared_extsi
// CHECK: %[[PACKED:.*]] = xevm.bitcast_shuffle {{.*}} : (vector<4xi8>) -> i32
// CHECK: %[[WIDE:.*]] = llvm.bitcast %[[PACKED]] : i32 to vector<4xi8>
// CHECK: %[[EXT:.*]] = arith.extsi %[[WIDE]] : vector<4xi8> to vector<4xi32>
// CHECK: gpu.return %[[WIDE]], %[[EXT]] : vector<4xi8>, vector<4xi32>
gpu.func @pack_shared_extsi(%a: vector<2xi8>) -> (vector<4xi8>, vector<4xi32>) {
  %nibbles = vector.bitcast %a : vector<2xi8> to vector<4xi4>
  %shuffled = xegpu.lane_shuffle %nibbles pack : vector<4xi4>
  %r0 = arith.extsi %shuffled : vector<4xi4> to vector<4xi8>
  %r1 = arith.extsi %shuffled : vector<4xi4> to vector<4xi32>
  gpu.return %r0, %r1 : vector<4xi8>, vector<4xi32>
}
}

// -----

// Nibbles bitcast from i32 elements are masked and shifted as i32 values. The
// first mask puts each nibble in a byte of its own. The second mask splits each
// i32 element into two 16-bit lanes with one nibble each. Bitcasts to i16 and
// interleaves then give the elements in order, with no extension.
gpu.module @test {
// CHECK-LABEL: gpu.func @extui_from_i32
// CHECK-SAME: %[[SRC:.*]]: vector<2xi32>
// CHECK-DAG: %[[FOUR:.*]] = arith.constant dense<4> : vector<2xi32>
// CHECK-DAG: %[[MASK4:.*]] = arith.constant dense<[[#0x0F0F0F0F]]> : vector<2xi32>
// CHECK: %[[SHIFTED:.*]] = arith.shrui %[[SRC]], %[[FOUR]] : vector<2xi32>
// CHECK: %[[LOW:.*]] = arith.andi %[[SRC]], %[[MASK4]] : vector<2xi32>
// CHECK: %[[HIGH:.*]] = arith.andi %[[SHIFTED]], %[[MASK4]] : vector<2xi32>
// CHECK-DAG: %[[EIGHT:.*]] = arith.constant dense<8> : vector<2xi32>
// CHECK-DAG: %[[MASK8:.*]] = arith.constant dense<[[#0x00FF00FF]]> : vector<2xi32>
// CHECK: %[[LOW_SHIFTED:.*]] = arith.shrui %[[LOW]], %[[EIGHT]] : vector<2xi32>
// CHECK-NEXT: %[[LL:.*]] = arith.andi %[[LOW]], %[[MASK8]] : vector<2xi32>
// CHECK-NEXT: %[[LH:.*]] = arith.andi %[[LOW_SHIFTED]], %[[MASK8]] : vector<2xi32>
// CHECK-NEXT: %[[HIGH_SHIFTED:.*]] = arith.shrui %[[HIGH]], %[[EIGHT]] : vector<2xi32>
// CHECK-NEXT: %[[HL:.*]] = arith.andi %[[HIGH]], %[[MASK8]] : vector<2xi32>
// CHECK-NEXT: %[[HH:.*]] = arith.andi %[[HIGH_SHIFTED]], %[[MASK8]] : vector<2xi32>
// CHECK-NEXT: %[[B0:.*]] = vector.bitcast %[[LL]] : vector<2xi32> to vector<4xi16>
// CHECK-NEXT: %[[B1:.*]] = vector.bitcast %[[LH]] : vector<2xi32> to vector<4xi16>
// CHECK-NEXT: %[[B2:.*]] = vector.bitcast %[[HL]] : vector<2xi32> to vector<4xi16>
// CHECK-NEXT: %[[B3:.*]] = vector.bitcast %[[HH]] : vector<2xi32> to vector<4xi16>
// CHECK-NEXT: %[[L:.*]] = vector.shuffle %[[B0]], %[[B1]] [0, 4, 1, 5, 2, 6, 3, 7] : vector<4xi16>, vector<4xi16>
// CHECK-NEXT: %[[H:.*]] = vector.shuffle %[[B2]], %[[B3]] [0, 4, 1, 5, 2, 6, 3, 7] : vector<4xi16>, vector<4xi16>
// CHECK-NEXT: %[[RES:.*]] = vector.shuffle %[[L]], %[[H]] [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15] : vector<8xi16>, vector<8xi16>
// CHECK-NEXT: gpu.return %[[RES]] : vector<16xi16>
gpu.func @extui_from_i32(%a: vector<2xi32>) -> vector<16xi16> {
  %nibbles = vector.bitcast %a : vector<2xi32> to vector<16xi4>
  %res = arith.extui %nibbles : vector<16xi4> to vector<16xi16>
  gpu.return %res : vector<16xi16>
}
}

// -----

// With an i16 source, the 16-bit lanes are whole elements. The shift by 8 alone
// gives the high byte, and no bitcast is needed. The i32 result is wider than
// the lanes, so each part is extended before the interleaves.
gpu.module @test {
// CHECK-LABEL: gpu.func @extui_from_i16_to_i32
// CHECK-SAME: %[[SRC:.*]]: vector<1xi16>
// CHECK-DAG: %[[FOUR:.*]] = arith.constant dense<4> : vector<1xi16>
// CHECK-DAG: %[[MASK4:.*]] = arith.constant dense<[[#0x0F0F]]> : vector<1xi16>
// CHECK: %[[SHIFTED:.*]] = arith.shrui %[[SRC]], %[[FOUR]] : vector<1xi16>
// CHECK: %[[LOW:.*]] = arith.andi %[[SRC]], %[[MASK4]] : vector<1xi16>
// CHECK: %[[HIGH:.*]] = arith.andi %[[SHIFTED]], %[[MASK4]] : vector<1xi16>
// CHECK-DAG: %[[EIGHT:.*]] = arith.constant dense<8> : vector<1xi16>
// CHECK-DAG: %[[MASK8:.*]] = arith.constant dense<[[#0x00FF]]> : vector<1xi16>
// CHECK: %[[LH:.*]] = arith.shrui %[[LOW]], %[[EIGHT]] : vector<1xi16>
// CHECK-NEXT: %[[LL:.*]] = arith.andi %[[LOW]], %[[MASK8]] : vector<1xi16>
// CHECK-NEXT: %[[HH:.*]] = arith.shrui %[[HIGH]], %[[EIGHT]] : vector<1xi16>
// CHECK-NEXT: %[[HL:.*]] = arith.andi %[[HIGH]], %[[MASK8]] : vector<1xi16>
// CHECK-NEXT: %[[E0:.*]] = arith.extui %[[LL]] : vector<1xi16> to vector<1xi32>
// CHECK-NEXT: %[[E1:.*]] = arith.extui %[[LH]] : vector<1xi16> to vector<1xi32>
// CHECK-NEXT: %[[E2:.*]] = arith.extui %[[HL]] : vector<1xi16> to vector<1xi32>
// CHECK-NEXT: %[[E3:.*]] = arith.extui %[[HH]] : vector<1xi16> to vector<1xi32>
// CHECK-NEXT: %[[L:.*]] = vector.shuffle %[[E0]], %[[E1]] [0, 1] : vector<1xi32>, vector<1xi32>
// CHECK-NEXT: %[[H:.*]] = vector.shuffle %[[E2]], %[[E3]] [0, 1] : vector<1xi32>, vector<1xi32>
// CHECK-NEXT: %[[RES:.*]] = vector.shuffle %[[L]], %[[H]] [0, 2, 1, 3] : vector<2xi32>, vector<2xi32>
// CHECK-NEXT: gpu.return %[[RES]] : vector<4xi32>
gpu.func @extui_from_i16_to_i32(%a: vector<1xi16>) -> vector<4xi32> {
  %nibbles = vector.bitcast %a : vector<1xi16> to vector<4xi4>
  %res = arith.extui %nibbles : vector<4xi4> to vector<4xi32>
  gpu.return %res : vector<4xi32>
}
}

// -----

// The signed form moves each nibble to the high half of its byte, so that an
// arithmetic shift of the byte sign-extends it. An i8 result needs no
// extension after the split. The printer writes the mask 0xF0F0 as -3856, so
// its check subtracts 2^16.
gpu.module @test {
// CHECK-LABEL: gpu.func @extsi_from_i16
// CHECK-SAME: %[[SRC:.*]]: vector<1xi16>
// CHECK-DAG: %[[FOUR:.*]] = arith.constant dense<4> : vector<1xi16>
// CHECK-DAG: %[[MASK:.*]] = arith.constant dense<[[#%d,0xF0F0 - 0x10000]]> : vector<1xi16>
// CHECK: %[[UP:.*]] = arith.shli %[[SRC]], %[[FOUR]] : vector<1xi16>
// CHECK: %[[LOW:.*]] = arith.andi %[[UP]], %[[MASK]] : vector<1xi16>
// CHECK: %[[HIGH:.*]] = arith.andi %[[SRC]], %[[MASK]] : vector<1xi16>
// CHECK: %[[LOWB:.*]] = vector.bitcast %[[LOW]] : vector<1xi16> to vector<2xi8>
// CHECK: %[[HIGHB:.*]] = vector.bitcast %[[HIGH]] : vector<1xi16> to vector<2xi8>
// CHECK: %[[BFOUR:.*]] = arith.constant dense<4> : vector<2xi8>
// CHECK: %[[LOWS:.*]] = arith.shrsi %[[LOWB]], %[[BFOUR]] : vector<2xi8>
// CHECK: %[[HIGHS:.*]] = arith.shrsi %[[HIGHB]], %[[BFOUR]] : vector<2xi8>
// CHECK-NEXT: %[[RES:.*]] = vector.shuffle %[[LOWS]], %[[HIGHS]] [0, 2, 1, 3] : vector<2xi8>, vector<2xi8>
// CHECK-NEXT: gpu.return %[[RES]] : vector<4xi8>
gpu.func @extsi_from_i16(%a: vector<1xi16>) -> vector<4xi8> {
  %nibbles = vector.bitcast %a : vector<1xi16> to vector<4xi4>
  %res = arith.extsi %nibbles : vector<4xi4> to vector<4xi8>
  gpu.return %res : vector<4xi8>
}
}

// -----

// Vector linearization turns the slices of a 1-D fragment into single-source
// vector.shuffle ops with a poison second operand. They move data too: widen
// the fragment before the shuffle, and the poison with it.
gpu.module @test {
// CHECK-LABEL: gpu.func @unpack_poison_shuffle_extui
// CHECK-SAME: %[[SRC:.*]]: vector<1xi8>
gpu.func @unpack_poison_shuffle_extui(%a: vector<1xi8>) -> (vector<1xi32>, vector<1xi32>) {
  // CHECK-DAG: %[[POISON:.*]] = ub.poison : vector<2xi8>
  // CHECK-DAG: %[[WIDE:.*]] = xevm.bitcast_shuffle {{.*}} : (i16) -> vector<2xi8>
  // CHECK: %[[LO:.*]] = vector.shuffle %[[WIDE]], %[[POISON]] [0] : vector<2xi8>, vector<2xi8>
  // CHECK: %[[HI:.*]] = vector.shuffle %[[WIDE]], %[[POISON]] [1] : vector<2xi8>, vector<2xi8>
  // CHECK: %[[RLO:.*]] = arith.extui %[[LO]] : vector<1xi8> to vector<1xi32>
  // CHECK: %[[RHI:.*]] = arith.extui %[[HI]] : vector<1xi8> to vector<1xi32>
  // CHECK: gpu.return %[[RLO]], %[[RHI]] : vector<1xi32>, vector<1xi32>
  %poison = ub.poison : vector<2xi4>
  %nibbles = vector.bitcast %a : vector<1xi8> to vector<2xi4>
  %shuffled = xegpu.lane_shuffle %nibbles unpack : vector<2xi4>
  %lo = vector.shuffle %shuffled, %poison [0] : vector<2xi4>, vector<2xi4>
  %hi = vector.shuffle %shuffled, %poison [1] : vector<2xi4>, vector<2xi4>
  %rlo = arith.extui %lo : vector<1xi4> to vector<1xi32>
  %rhi = arith.extui %hi : vector<1xi4> to vector<1xi32>
  gpu.return %rlo, %rhi : vector<1xi32>, vector<1xi32>
}
}

// -----

// A shuffle of the fragment with itself moves data too.
gpu.module @test {
// CHECK-LABEL: gpu.func @pack_self_shuffle_extsi
// CHECK: %[[WIDE:.*]] = llvm.bitcast {{.*}} : i32 to vector<4xi8>
// CHECK: %[[REV:.*]] = vector.shuffle %[[WIDE]], %[[WIDE]] [3, 2, 1, 0] : vector<4xi8>, vector<4xi8>
// CHECK: %[[RES:.*]] = arith.extsi %[[REV]] : vector<4xi8> to vector<4xi32>
// CHECK: gpu.return %[[RES]] : vector<4xi32>
gpu.func @pack_self_shuffle_extsi(%a: vector<2xi8>) -> vector<4xi32> {
  %nibbles = vector.bitcast %a : vector<2xi8> to vector<4xi4>
  %shuffled = xegpu.lane_shuffle %nibbles pack : vector<4xi4>
  %rev = vector.shuffle %shuffled, %shuffled [3, 2, 1, 0] : vector<4xi4>, vector<4xi4>
  %res = arith.extsi %rev : vector<4xi4> to vector<4xi32>
  gpu.return %res : vector<4xi32>
}
}
