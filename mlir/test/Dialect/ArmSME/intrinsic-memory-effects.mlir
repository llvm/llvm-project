// RUN: mlir-opt %s -cse | FileCheck %s

// Identical tile slice reads with no ZA write in between are merged.

// CHECK-LABEL: llvm.func @cse_read_horiz
// CHECK:         %[[R:.*]] = "arm_sme.intr.read.horiz"
// CHECK-NOT:     "arm_sme.intr.read.horiz"
// CHECK:         llvm.add %[[R]], %[[R]]
llvm.func @cse_read_horiz(%a: vector<[16]xi8>, %mask: vector<[16]xi1>, %slice: i32) -> vector<[16]xi8> {
  %p = "arm_sme.intr.read.horiz"(%a, %mask, %slice) <{tile_id = 0 : i32}> :
    (vector<[16]xi8>, vector<[16]xi1>, i32) -> vector<[16]xi8>
  %q = "arm_sme.intr.read.horiz"(%a, %mask, %slice) <{tile_id = 0 : i32}> :
    (vector<[16]xi8>, vector<[16]xi1>, i32) -> vector<[16]xi8>
  %s = llvm.add %p, %q : vector<[16]xi8>
  llvm.return %s : vector<[16]xi8>
}

// CHECK-LABEL: llvm.func @cse_read_vert
// CHECK:         %[[R:.*]] = "arm_sme.intr.read.vert"
// CHECK-NOT:     "arm_sme.intr.read.vert"
// CHECK:         llvm.add %[[R]], %[[R]]
llvm.func @cse_read_vert(%a: vector<[16]xi8>, %mask: vector<[16]xi1>, %slice: i32) -> vector<[16]xi8> {
  %p = "arm_sme.intr.read.vert"(%a, %mask, %slice) <{tile_id = 0 : i32}> :
    (vector<[16]xi8>, vector<[16]xi1>, i32) -> vector<[16]xi8>
  %q = "arm_sme.intr.read.vert"(%a, %mask, %slice) <{tile_id = 0 : i32}> :
    (vector<[16]xi8>, vector<[16]xi1>, i32) -> vector<[16]xi8>
  %s = llvm.add %p, %q : vector<[16]xi8>
  llvm.return %s : vector<[16]xi8>
}

// A ZA write between the reads must keep both reads.

// CHECK-LABEL: llvm.func @no_cse_across_write
// CHECK:         "arm_sme.intr.read.horiz"
// CHECK:         "arm_sme.intr.write.horiz"
// CHECK:         "arm_sme.intr.read.horiz"
llvm.func @no_cse_across_write(%a: vector<[16]xi8>, %mask: vector<[16]xi1>, %slice: i32,
                               %new: vector<[16]xi8>) -> vector<[16]xi8> {
  %p = "arm_sme.intr.read.horiz"(%a, %mask, %slice) <{tile_id = 0 : i32}> :
    (vector<[16]xi8>, vector<[16]xi1>, i32) -> vector<[16]xi8>
  "arm_sme.intr.write.horiz"(%slice, %mask, %new) <{tile_id = 0 : i32}> :
    (i32, vector<[16]xi1>, vector<[16]xi8>) -> ()
  %q = "arm_sme.intr.read.horiz"(%a, %mask, %slice) <{tile_id = 0 : i32}> :
    (vector<[16]xi8>, vector<[16]xi1>, i32) -> vector<[16]xi8>
  %s = llvm.add %p, %q : vector<[16]xi8>
  llvm.return %s : vector<[16]xi8>
}
