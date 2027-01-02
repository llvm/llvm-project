// RUN: mlir-translate --mlir-to-llvmir -verify-diagnostics -split-input-file %s

llvm.func @tcgen05_ld_red_add(%addr : !llvm.ptr<6>) {
  // expected-error @below {{only min and max reduction kinds are supported}}
  %data, %redval = nvvm.tcgen05.ld.red add %addr  shape = shape_32x32b : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen05_ld_red_and(%addr : !llvm.ptr<6>) {
  // expected-error @below {{only min and max reduction kinds are supported}}
  %data, %redval = nvvm.tcgen05.ld.red and %addr  shape = shape_32x32b : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen05_ld_red_same_types(%addr : !llvm.ptr<6>) {
  // expected-error @below {{type of reduction value and element type of vector data should match}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_32x32b : vector<2 x i32>, f32
  llvm.return
}

// -----

llvm.func @tcgen05_ld_red_i32_abs_nan(%addr : !llvm.ptr<6>) {
  // expected-error @below {{abs or nan is only applicable for f32 type}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_32x32b abs nan : vector<2 x i32>, i32
  llvm.return
}


// -----

llvm.func @tcgen05_ld_red_i32_abs_nan(%addr : !llvm.ptr<6>) {
  // expected-error @below {{abs or nan is only applicable for f32 type}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_32x32b abs : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen05_ld_red_i32_abs_nan(%addr : !llvm.ptr<6>) {
  // expected-error @below {{abs or nan is only applicable for f32 type}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_32x32b nan : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen05_ld_red_16x32bx2_no_offset(%addr : !llvm.ptr<6>) {
  // expected-error @below {{shape 16x32bx2 requires offset argument}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_16x32bx2 : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen05_ld_red_32x32b_offset(%addr : !llvm.ptr<6>, %offset : i64) {
  // expected-error @below {{offset argument is only supported for shape 16x32bx2}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr, %offset  shape = shape_32x32b : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen_ld_red_shape_16x64b_invalid(%addr: !llvm.ptr<6>) {
  // expected-error @below {{tcgen05.ld.red only supports shape 16x32bx2 and 32x32b}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_16x64b : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen_ld_red_shape_16x128b_invalid(%addr: !llvm.ptr<6>) {
  // expected-error @below {{tcgen05.ld.red only supports shape 16x32bx2 and 32x32b}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_16x128b : vector<2 x i32>, i32
  llvm.return
}

// -----

llvm.func @tcgen_ld_red_shape_16x256b_invalid(%addr: !llvm.ptr<6>) {
  // expected-error @below {{tcgen05.ld.red only supports shape 16x32bx2 and 32x32b}}
  %data, %redval = nvvm.tcgen05.ld.red min %addr  shape = shape_16x256b : vector<2 x i32>, i32
  llvm.return
}

