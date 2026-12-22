// RUN: mlir-opt %s --convert-amdgpu-to-rocdl=arch=amdgpu9.42-amd-amdhsa --split-input-file -verify-diagnostics

// The compare-and-swap intrinsic only supports 32-bit and 64-bit values.
func.func @cmpswap_16_bits(%src : f16, %cmp : f16, %buf : memref<64xf16>, %idx : i32) -> f16 {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op compare-and-swap requires a 32-bit or 64-bit value, got 'f16'}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : f16 -> memref<64xf16>, i32
  func.return %dst : f16
}

// -----

func.func @cmpswap_48_bits(%src : vector<3xf16>, %cmp : vector<3xf16>, %buf : memref<64xf16>, %idx : i32) -> vector<3xf16> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op compare-and-swap requires a 32-bit or 64-bit value, got 'vector<3xf16>'}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<3xf16> -> memref<64xf16>, i32
  func.return %dst : vector<3xf16>
}

// -----

func.func @cmpswap_128_bits(%src : vector<4xi32>, %cmp : vector<4xi32>, %buf : memref<64xi32>, %idx : i32) -> vector<4xi32> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op compare-and-swap requires a 32-bit or 64-bit value, got 'vector<4xi32>'}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<4xi32> -> memref<64xi32>, i32
  func.return %dst : vector<4xi32>
}

// -----

// Sub-byte elements don't have byte offsets.
func.func @cmpswap_sub_byte_elements(%src : vector<16xi4>, %cmp : vector<16xi4>, %buf : memref<64xi4>, %idx : i32) -> vector<16xi4> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op compare-and-swap does not support 'vector<16xi4>'}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<16xi4> -> memref<64xi4>, i32
  func.return %dst : vector<16xi4>
}

// -----

func.func @cmpswap_scalable_vector(%src : vector<[2]xi32>, %cmp : vector<[2]xi32>, %buf : memref<64xi32>, %idx : i32) -> vector<[2]xi32> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op compare-and-swap does not support 'vector<[2]xi32>'}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<[2]xi32> -> memref<64xi32>, i32
  func.return %dst : vector<[2]xi32>
}

// -----

func.func @cmpswap_pointer_vector(%src : vector<1x!ptr.ptr<#llvm.address_space<0>>>, %cmp : vector<1x!ptr.ptr<#llvm.address_space<0>>>, %buf : memref<64x!ptr.ptr<#llvm.address_space<0>>>, %idx : i32) -> vector<1x!ptr.ptr<#llvm.address_space<0>>> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op compare-and-swap does not support 'vector<1x!ptr.ptr<#llvm.address_space<0>>>'}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<1x!ptr.ptr<#llvm.address_space<0>>> -> memref<64x!ptr.ptr<#llvm.address_space<0>>>, i32
  func.return %dst : vector<1x!ptr.ptr<#llvm.address_space<0>>>
}

// -----

// The total width is computed without overflowing 32 bits.
func.func @cmpswap_huge_vector(%src : vector<134217730xi32>, %cmp : vector<134217730xi32>, %buf : memref<64xi32>, %idx : i32) -> vector<134217730xi32> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op Total width of loads or stores must be no more than 128 bits, but we call for 4294967360 bits. This should've been caught in validation}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<134217730xi32> -> memref<64xi32>, i32
  func.return %dst : vector<134217730xi32>
}

// -----

// The element count is not truncated to 32 bits.
func.func @cmpswap_huge_vector_count(%src : vector<4294967298xi32>, %cmp : vector<4294967298xi32>, %buf : memref<64xi32>, %idx : i32) -> vector<4294967298xi32> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op Total width of loads or stores must be no more than 128 bits, but we call for 137438953536 bits. This should've been caught in validation}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<4294967298xi32> -> memref<64xi32>, i32
  func.return %dst : vector<4294967298xi32>
}

// -----

// The total width saturates instead of wrapping around 64 bits.
func.func @cmpswap_huge_vector_width(%src : vector<576460752303423490xi32>, %cmp : vector<576460752303423490xi32>, %buf : memref<64xi32>, %idx : i32) -> vector<576460752303423490xi32> {
  // expected-error@below {{'amdgpu.raw_buffer_atomic_cmpswap' op Total width of loads or stores must be no more than 128 bits, but we call for 18446744073709551615 bits. This should've been caught in validation}}
  // expected-error@below {{failed to legalize operation 'amdgpu.raw_buffer_atomic_cmpswap'}}
  %dst = amdgpu.raw_buffer_atomic_cmpswap boundsCheck(true) %src, %cmp -> %buf[%idx] : vector<576460752303423490xi32> -> memref<64xi32>, i32
  func.return %dst : vector<576460752303423490xi32>
}
