// RUN: mlir-opt %s --cse | FileCheck %s

// CHECK-LABEL: func.func @zip_x2_cse
func.func @zip_x2_cse(%a: vector<[4]xi32>, %b: vector<[4]xi32>)
    -> (!llvm.struct<(vector<[4]xi32>, vector<[4]xi32>)>,
        !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>)>) {
  // CHECK: %[[ZIP:.*]] = "arm_sve.intr.zip.x2"
  // CHECK-NOT: "arm_sve.intr.zip.x2"
  // CHECK: return %[[ZIP]], %[[ZIP]]
  %0 = "arm_sve.intr.zip.x2"(%a, %b)
      : (vector<[4]xi32>, vector<[4]xi32>)
      -> !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>)>
  %1 = "arm_sve.intr.zip.x2"(%a, %b)
      : (vector<[4]xi32>, vector<[4]xi32>)
      -> !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>)>
  return %0, %1
      : !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>)>,
        !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>)>
}
// CHECK-LABEL: func.func @zip_x4_cse
func.func @zip_x4_cse(%a: vector<[4]xi32>, %b: vector<[4]xi32>, %c: vector<[4]xi32>, %d: vector<[4]xi32>) 
    -> (!llvm.struct<(vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)>,
        !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)>) {
  // CHECK: %[[ZIP:.*]] = "arm_sve.intr.zip.x4"
  // CHECK-NOT: "arm_sve.intr.zip.x4"
  // CHECK: return %[[ZIP]], %[[ZIP]]
  %0 = "arm_sve.intr.zip.x4"(%a, %b, %c, %d)
      : (vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)
      -> !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)>
  %1 = "arm_sve.intr.zip.x4"(%a, %b, %c, %d)
      : (vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)
      -> !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)>
  return %0, %1
      : !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)>,
        !llvm.struct<(vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>, vector<[4]xi32>)>
}