// RUN: mlir-opt %s -convert-vector-to-llvm=enable-x86 -convert-to-llvm -reconcile-unrealized-casts | mlir-translate -mlir-to-llvmir | FileCheck %s

// CHECK-LABEL: define {{.*}}@avx_broadcast(
// CHECK: %[[PTR:.*]] = addrspacecast ptr addrspace(1) {{.*}} to ptr
// CHECK: @llvm.x86.vbcstnebf162ps128(ptr %[[PTR]])
func.func @avx_broadcast(%a: memref<1xbf16, 1>) -> vector<4xf32> {
  %v = x86.avx.bcst_to_f32.packed %a : memref<1xbf16, 1> -> vector<4xf32>
  return %v : vector<4xf32>
}

// CHECK-LABEL: define {{.*}}@avx_convert(
// CHECK: @llvm.x86.vcvtneebf162ps128(ptr
// CHECK: @llvm.x86.vcvtneobf162ps128(ptr
func.func @avx_convert(%a: memref<8xbf16, 1>) -> vector<4xf32> {
  %even = x86.avx.cvt.packed.even.indexed_to_f32 %a : memref<8xbf16, 1> -> vector<4xf32>
  %odd = x86.avx.cvt.packed.odd.indexed_to_f32 %a : memref<8xbf16, 1> -> vector<4xf32>
  %sum = arith.addf %even, %odd : vector<4xf32>
  return %sum : vector<4xf32>
}

// CHECK-LABEL: define void @amx_copy(
// CHECK: getelementptr {{.*}}ptr addrspace(1)
// CHECK: %[[SRC:.*]] = addrspacecast ptr addrspace(1) {{.*}} to ptr
// CHECK: @llvm.x86.tileloadd64.internal({{.*}}ptr %[[SRC]],
// CHECK: %[[DST:.*]] = addrspacecast ptr addrspace(2) {{.*}} to ptr
// CHECK: @llvm.x86.tilestored64.internal({{.*}}ptr %[[DST]],
func.func @amx_copy(%src: memref<?x?xi8, 1>, %dst: memref<?x?xi8, 2>, %i: index) {
  %v = x86.amx.tile_load %src[%i, %i] : memref<?x?xi8, 1> into !x86.amx.tile<16x64xi8>
  x86.amx.tile_store %dst[%i, %i], %v : memref<?x?xi8, 2>, !x86.amx.tile<16x64xi8>
  return
}
