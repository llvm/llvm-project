// RUN: mlir-translate -mlir-to-llvmir -verify-diagnostics -split-input-file %s

llvm.func @compare_and_set_invalid_v8i8(%a: vector<8xi8>, %b: vector<8xi8>) -> vector<8xi8> {
  // expected-error @below {{'nvvm.compare.and.set' op operand #0 must be fixed-length vector of 8-bit signless integer values of length 4 or fixed-length vector of 16-bit signless integer values of length 2, but got 'vector<8xi8>'}}
  %res = nvvm.compare.and.set <ueq> %a, %b : vector<8xi8>
  llvm.return %res : vector<8xi8>
}

// -----

llvm.func @compare_and_set_invalid_v2i32(%a: vector<2xi32>, %b: vector<2xi32>) -> vector<2xi32> {
  // expected-error @below {{'nvvm.compare.and.set' op operand #0 must be fixed-length vector of 8-bit signless integer values of length 4 or fixed-length vector of 16-bit signless integer values of length 2, but got 'vector<2xi32>'}}
  %res = nvvm.compare.and.set <ueq> %a, %b : vector<2xi32>
  llvm.return %res : vector<2xi32>
}

// -----

llvm.func @compare_and_set_invalid_i32(%a: i32, %b: i32) -> i32 {
  // expected-error @below {{'nvvm.compare.and.set' op operand #0 must be fixed-length vector of 8-bit signless integer values of length 4 or fixed-length vector of 16-bit signless integer values of length 2, but got 'i32'}}
  %res = nvvm.compare.and.set <ueq> %a, %b : i32
  llvm.return %res : i32
}

// -----

llvm.func @compare_and_set_type_mismatch(%a: vector<4xi8>, %b: vector<2xi16>) -> vector<4xi8> {
  // expected-error @below {{'nvvm.compare.and.set' op requires the same type for all operands and results}}
  %res = "nvvm.compare.and.set"(%a, %b) <{cmpOp = #nvvm.compare_op_kind<ueq>}> : (vector<4xi8>, vector<2xi16>) -> vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// -----

llvm.func @compare_and_set_invalid_cmp_op(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // expected-error @+2 {{expected ::mlir::NVVM::CompareOpKind to be one of: ueq, une, ugt, uge, ult, ule, seq, sne, sgt, sge, slt, sle}}
  // expected-error @+1 {{failed to parse CompareOpKindAttr parameter 'value' which is to be a `::mlir::NVVM::CompareOpKind`}}
  %res = nvvm.compare.and.set <eq> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}
