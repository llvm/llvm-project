// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// CHECK-LABEL: @compare_and_set_ueq_v4i8
llvm.func @compare_and_set_ueq_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=ueq */ i32 0)
  %res = nvvm.compare.and.set <ueq> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_une_v4i8
llvm.func @compare_and_set_une_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=une */ i32 1)
  %res = nvvm.compare.and.set <une> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_ugt_v4i8
llvm.func @compare_and_set_ugt_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=ugt */ i32 2)
  %res = nvvm.compare.and.set <ugt> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_uge_v4i8
llvm.func @compare_and_set_uge_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=uge */ i32 3)
  %res = nvvm.compare.and.set <uge> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_ult_v4i8
llvm.func @compare_and_set_ult_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=ult */ i32 4)
  %res = nvvm.compare.and.set <ult> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_ule_v4i8
llvm.func @compare_and_set_ule_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=ule */ i32 5)
  %res = nvvm.compare.and.set <ule> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_seq_v4i8
llvm.func @compare_and_set_seq_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=seq */ i32 6)
  %res = nvvm.compare.and.set <seq> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_sne_v4i8
llvm.func @compare_and_set_sne_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=sne */ i32 7)
  %res = nvvm.compare.and.set <sne> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_sgt_v4i8
llvm.func @compare_and_set_sgt_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=sgt */ i32 8)
  %res = nvvm.compare.and.set <sgt> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_sge_v4i8
llvm.func @compare_and_set_sge_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=sge */ i32 9)
  %res = nvvm.compare.and.set <sge> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_slt_v4i8
llvm.func @compare_and_set_slt_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=slt */ i32 10)
  %res = nvvm.compare.and.set <slt> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_sle_v4i8
llvm.func @compare_and_set_sle_v4i8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {
  // CHECK: call <4 x i8> @llvm.nvvm.compare.and.set.v4i8(<4 x i8> %{{.*}}, <4 x i8> %{{.*}}, /* cmpOp=sle */ i32 11)
  %res = nvvm.compare.and.set <sle> %a, %b : vector<4xi8>
  llvm.return %res : vector<4xi8>
}

// CHECK-LABEL: @compare_and_set_ueq_v2i16
llvm.func @compare_and_set_ueq_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=ueq */ i32 0)
  %res = nvvm.compare.and.set <ueq> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_une_v2i16
llvm.func @compare_and_set_une_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=une */ i32 1)
  %res = nvvm.compare.and.set <une> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_ugt_v2i16
llvm.func @compare_and_set_ugt_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=ugt */ i32 2)
  %res = nvvm.compare.and.set <ugt> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_uge_v2i16
llvm.func @compare_and_set_uge_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=uge */ i32 3)
  %res = nvvm.compare.and.set <uge> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_ult_v2i16
llvm.func @compare_and_set_ult_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=ult */ i32 4)
  %res = nvvm.compare.and.set <ult> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_ule_v2i16
llvm.func @compare_and_set_ule_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=ule */ i32 5)
  %res = nvvm.compare.and.set <ule> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_seq_v2i16
llvm.func @compare_and_set_seq_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=seq */ i32 6)
  %res = nvvm.compare.and.set <seq> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_sne_v2i16
llvm.func @compare_and_set_sne_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=sne */ i32 7)
  %res = nvvm.compare.and.set <sne> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_sgt_v2i16
llvm.func @compare_and_set_sgt_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=sgt */ i32 8)
  %res = nvvm.compare.and.set <sgt> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_sge_v2i16
llvm.func @compare_and_set_sge_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=sge */ i32 9)
  %res = nvvm.compare.and.set <sge> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_slt_v2i16
llvm.func @compare_and_set_slt_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=slt */ i32 10)
  %res = nvvm.compare.and.set <slt> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}

// CHECK-LABEL: @compare_and_set_sle_v2i16
llvm.func @compare_and_set_sle_v2i16(%a: vector<2xi16>, %b: vector<2xi16>) -> vector<2xi16> {
  // CHECK: call <2 x i16> @llvm.nvvm.compare.and.set.v2i16(<2 x i16> %{{.*}}, <2 x i16> %{{.*}}, /* cmpOp=sle */ i32 11)
  %res = nvvm.compare.and.set <sle> %a, %b : vector<2xi16>
  llvm.return %res : vector<2xi16>
}
