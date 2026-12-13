// RUN: mlir-opt %s --pass-pipeline="builtin.module(llvm.func(mem2reg))" | FileCheck %s
// RUN: mlir-opt %s --pass-pipeline="builtin.module(llvm.func(sroa))" | FileCheck %s

// Unknown lengths prevent promoting or splitting the affected memory slots.

// CHECK-LABEL: llvm.func @memset_dynamic
// CHECK-SAME: %[[VAL:[[:alnum:]]+]]: i8, %[[LEN:[[:alnum:]]+]]: i64
// CHECK: %[[PTR:[[:alnum:]]+]] = llvm.alloca {{.*}} x i32
// CHECK: "llvm.intr.memset.inline"(%[[PTR]], %[[VAL]], %[[LEN]])
// CHECK: %[[RESULT:[[:alnum:]]+]] = llvm.load %[[PTR]]
// CHECK: llvm.return %[[RESULT]]
llvm.func @memset_dynamic(%val: i8, %len: i64) -> i32 {
  %one = llvm.mlir.constant(1 : i32) : i32
  %ptr = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
  %initial = llvm.mlir.constant(42 : i32) : i32
  llvm.store %initial, %ptr : i32, !llvm.ptr
  "llvm.intr.memset.inline"(%ptr, %val, %len) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
  %result = llvm.load %ptr : !llvm.ptr -> i32
  llvm.return %result : i32
}

// CHECK-LABEL: llvm.func @memcpy_dynamic
// CHECK-SAME: %[[SRC:[[:alnum:]]+]]: !llvm.ptr, %[[LEN:[[:alnum:]]+]]: i32
// CHECK: %[[PTR:[[:alnum:]]+]] = llvm.alloca {{.*}} x i32
// CHECK: "llvm.intr.memcpy.inline"(%[[PTR]], %[[SRC]], %[[LEN]])
// CHECK: %[[RESULT:[[:alnum:]]+]] = llvm.load %[[PTR]]
// CHECK: llvm.return %[[RESULT]]
llvm.func @memcpy_dynamic(%src: !llvm.ptr, %len: i32) -> i32 {
  %one = llvm.mlir.constant(1 : i32) : i32
  %ptr = llvm.alloca %one x i32 : (i32) -> !llvm.ptr
  %initial = llvm.mlir.constant(42 : i32) : i32
  llvm.store %initial, %ptr : i32, !llvm.ptr
  "llvm.intr.memcpy.inline"(%ptr, %src, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i32) -> ()
  %result = llvm.load %ptr : !llvm.ptr -> i32
  llvm.return %result : i32
}

// CHECK-LABEL: llvm.func @memset_array_dynamic
// CHECK-SAME: %[[VAL:[[:alnum:]]+]]: i8, %[[LEN:[[:alnum:]]+]]: i32
// CHECK: %[[PTR:[[:alnum:]]+]] = llvm.alloca {{.*}} x !llvm.array<2 x i32>
// CHECK: %[[ELEMENT:[[:alnum:]]+]] = llvm.getelementptr %[[PTR]][0, 1]
// CHECK: "llvm.intr.memset.inline"(%[[PTR]], %[[VAL]], %[[LEN]])
// CHECK: %[[RESULT:[[:alnum:]]+]] = llvm.load %[[ELEMENT]]
// CHECK: llvm.return %[[RESULT]]
llvm.func @memset_array_dynamic(%val: i8, %len: i32) -> i32 {
  %one = llvm.mlir.constant(1 : i32) : i32
  %ptr = llvm.alloca %one x !llvm.array<2 x i32> : (i32) -> !llvm.ptr
  %element = llvm.getelementptr %ptr[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i32>
  %initial = llvm.mlir.constant(42 : i32) : i32
  llvm.store %initial, %element : i32, !llvm.ptr
  "llvm.intr.memset.inline"(%ptr, %val, %len) <{isVolatile = false}> : (!llvm.ptr, i8, i32) -> ()
  %result = llvm.load %element : !llvm.ptr -> i32
  llvm.return %result : i32
}

// CHECK-LABEL: llvm.func @memcpy_array_dynamic
// CHECK-SAME: %[[SRC:[[:alnum:]]+]]: !llvm.ptr, %[[LEN:[[:alnum:]]+]]: i64
// CHECK: %[[PTR:[[:alnum:]]+]] = llvm.alloca {{.*}} x !llvm.array<2 x i32>
// CHECK: %[[ELEMENT:[[:alnum:]]+]] = llvm.getelementptr %[[PTR]][0, 1]
// CHECK: "llvm.intr.memcpy.inline"(%[[PTR]], %[[SRC]], %[[LEN]])
// CHECK: %[[RESULT:[[:alnum:]]+]] = llvm.load %[[ELEMENT]]
// CHECK: llvm.return %[[RESULT]]
llvm.func @memcpy_array_dynamic(%src: !llvm.ptr, %len: i64) -> i32 {
  %one = llvm.mlir.constant(1 : i32) : i32
  %ptr = llvm.alloca %one x !llvm.array<2 x i32> : (i32) -> !llvm.ptr
  %element = llvm.getelementptr %ptr[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i32>
  %initial = llvm.mlir.constant(42 : i32) : i32
  llvm.store %initial, %element : i32, !llvm.ptr
  "llvm.intr.memcpy.inline"(%ptr, %src, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  %result = llvm.load %element : !llvm.ptr -> i32
  llvm.return %result : i32
}

// CHECK-LABEL: llvm.func @memcpy_array_source_dynamic
// CHECK-SAME: %[[DST:[[:alnum:]]+]]: !llvm.ptr, %[[LEN:[[:alnum:]]+]]: i64
// CHECK: %[[PTR:[[:alnum:]]+]] = llvm.alloca {{.*}} x !llvm.array<2 x i32>
// CHECK: %[[ELEMENT:[[:alnum:]]+]] = llvm.getelementptr %[[PTR]][0, 1]
// CHECK: llvm.store {{.*}}, %[[ELEMENT]]
// CHECK: "llvm.intr.memcpy.inline"(%[[DST]], %[[PTR]], %[[LEN]])
llvm.func @memcpy_array_source_dynamic(%dst: !llvm.ptr, %len: i64) {
  %one = llvm.mlir.constant(1 : i32) : i32
  %ptr = llvm.alloca %one x !llvm.array<2 x i32> : (i32) -> !llvm.ptr
  %element = llvm.getelementptr %ptr[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<2 x i32>
  %initial = llvm.mlir.constant(42 : i32) : i32
  llvm.store %initial, %element : i32, !llvm.ptr
  "llvm.intr.memcpy.inline"(%dst, %ptr, %len) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  llvm.return
}
