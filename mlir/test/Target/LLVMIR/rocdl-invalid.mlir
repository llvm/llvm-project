// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

llvm.func @permlanex16_invalid_controls(%src: f32, %sel: i64) -> f32 {
  // expected-error @below {{operand #2 must be 32-bit signless integer, but got 'i64'}}
  %res = "rocdl.permlanex16"(%src, %src, %sel, %sel) <{fi = false, boundControl = false}> : (f32, f32, i64, i64) -> f32
  llvm.return %res : f32
}

// -----

llvm.func @permlanex16_invalid_src2(%src: f32, %lo: i32, %hi: i64) -> f32 {
  // expected-error @below {{operand #3 must be 32-bit signless integer, but got 'i64'}}
  %res = "rocdl.permlanex16"(%src, %src, %lo, %hi) <{fi = false, boundControl = false}> : (f32, f32, i32, i64) -> f32
  llvm.return %res : f32
}

// -----

// expected-error @below {{rocdl.flat_work_group_size must match rocdl.reqd_work_group_size}}
llvm.func @reqd_work_group_size_flat_work_group_size_mismatch()
    attributes {rocdl.kernel,
      rocdl.flat_work_group_size = "16,128",
      rocdl.reqd_work_group_size = array<i32: 32, 2, 1>} {
  llvm.return
}

// -----

// expected-error @below {{rocdl.max_flat_work_group_size must match rocdl.reqd_work_group_size}}
llvm.func @reqd_work_group_size_max_flat_work_group_size_mismatch()
    attributes {rocdl.kernel,
      rocdl.max_flat_work_group_size = 128 : index,
      rocdl.reqd_work_group_size = array<i32: 32, 2, 1>} {
  llvm.return
}

// -----

llvm.func @rocdl_deprecated_ignore_denormal_mode(%ptr: !llvm.ptr<1>, %data: f32) {
  // expected-warning @below {{rocdl.ignore_denormal_mode is deprecated; use ignore_denormal_mode on llvm.atomicrmw instead}}
  llvm.atomicrmw fadd %ptr, %data monotonic {rocdl.ignore_denormal_mode} : !llvm.ptr<1>, f32
  llvm.return
}
