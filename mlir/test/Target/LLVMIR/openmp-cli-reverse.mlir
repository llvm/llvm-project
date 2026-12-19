// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s --enable-var-scope


llvm.func @reverse_trivial_loop(%baseptr: !llvm.ptr, %tc: i32) -> () {
  %literal_cli = omp.new_cli
  omp.canonical_loop(%literal_cli) %iv : i32 in range(%tc) {
    %ptr = llvm.getelementptr inbounds %baseptr[%iv] : (!llvm.ptr, i32) -> !llvm.ptr, f32
    %val = llvm.mlir.constant(42.0 : f32) : f32
    llvm.store %val, %ptr : f32, !llvm.ptr
    omp.terminator
  }
  omp.reverse <- (%literal_cli)
  llvm.return
}


// The body uses tripcount - 1 - iv in place of the induction variable.

// CHECK-LABEL: define void @reverse_trivial_loop(
// CHECK-SAME:    ptr %[[BASEPTR:.+]], i32 %[[TC:.+]]) {
// CHECK:         %[[IV:.+]] = phi i32 [ 0, %{{.+}} ], [ %{{.+}}, %{{.+}} ]
// CHECK:         %[[LAST:.+]] = sub nuw i32 %[[TC]], 1
// CHECK-NEXT:    %[[REVIV:.+]] = sub nuw i32 %[[LAST]], %[[IV]]
// CHECK:         %[[IDX:.+]] = sext i32 %[[REVIV]] to i64
// CHECK-NEXT:    getelementptr inbounds [4 x i8], ptr %[[BASEPTR]], i64 %[[IDX]]


// Reverse the inner loop of a nest. Only the inner loop's logical iteration
// number is reversed.
llvm.func @reverse_inner_loop(%baseptr: !llvm.ptr, %tc1: i32, %tc2: i32) -> () {
  %outer_cli = omp.new_cli
  %inner_cli = omp.new_cli
  omp.canonical_loop(%outer_cli) %iv1 : i32 in range(%tc1) {
    omp.canonical_loop(%inner_cli) %iv2 : i32 in range(%tc2) {
      %ptr = llvm.getelementptr inbounds %baseptr[%iv2] : (!llvm.ptr, i32) -> !llvm.ptr, i32
      llvm.store %iv1, %ptr : i32, !llvm.ptr
      omp.terminator
    }
    omp.terminator
  }
  omp.reverse <- (%inner_cli)
  llvm.return
}

// CHECK-LABEL: define void @reverse_inner_loop(
// CHECK-SAME:      ptr %[[BASEPTR:.+]], i32 %[[TC1:.+]], i32 %[[TC2:.+]]) {
// CHECK:         %[[OUTER_IV:.+]] = phi i32 [ 0, %{{.+}} ], [ %{{.+}}, %{{.+}} ]
// CHECK:         %[[INNER_IV:.+]] = phi i32 [ 0, %{{.+}} ], [ %{{.+}}, %{{.+}} ]
// CHECK:         %[[LAST:.+]] = sub nuw i32 %[[TC2]], 1
// CHECK-NEXT:    %[[REVIV:.+]] = sub nuw i32 %[[LAST]], %[[INNER_IV]]
// CHECK:         %[[IDX:.+]] = sext i32 %[[REVIV]] to i64
// CHECK-NEXT:    %[[PTR:.+]] = getelementptr inbounds [4 x i8], ptr %[[BASEPTR]], i64 %[[IDX]]
// CHECK-NEXT:    store i32 %[[OUTER_IV]], ptr %[[PTR]], align 4


// Tile the reversed loop. The reversal uses the trip count of the reversed loop
// and the logical iteration number that the grid and intratile loops compute.
llvm.func @tile_reversed_loop(%baseptr: !llvm.ptr, %tc: i32, %ts: i32) -> () {
  %canonloop = omp.new_cli
  %reversed = omp.new_cli
  omp.canonical_loop(%canonloop) %iv : i32 in range(%tc) {
    %ptr = llvm.getelementptr inbounds %baseptr[%iv] : (!llvm.ptr, i32) -> !llvm.ptr, f32
    %val = llvm.mlir.constant(42.0 : f32) : f32
    llvm.store %val, %ptr : f32, !llvm.ptr
    omp.terminator
  }
  omp.reverse (%reversed) <- (%canonloop)
  omp.tile <- (%reversed) sizes(%ts : i32)
  llvm.return
}

// CHECK-LABEL: define void @tile_reversed_loop(
// CHECK-SAME:      ptr %[[BASEPTR:.+]], i32 %[[TC:.+]], i32 %[[TS:.+]]) {
// CHECK:         %[[FLOOR_IV:.+]] = phi i32 [ 0, %{{.+}} ], [ %{{.+}}, %{{.+}} ]
// CHECK:         %[[TILE_IV:.+]] = phi i32 [ 0, %{{.+}} ], [ %{{.+}}, %{{.+}} ]
// CHECK:         %[[SCALE:.+]] = mul nuw i32 %[[TS]], %[[FLOOR_IV]]
// CHECK-NEXT:    %[[SHIFT:.+]] = add nuw i32 %[[SCALE]], %[[TILE_IV]]
// CHECK:         %[[LAST:.+]] = sub nuw i32 %[[TC]], 1
// CHECK-NEXT:    %[[REVIV:.+]] = sub nuw i32 %[[LAST]], %[[SHIFT]]
// CHECK:         %[[IDX:.+]] = sext i32 %[[REVIV]] to i64
// CHECK-NEXT:    getelementptr inbounds [4 x i8], ptr %[[BASEPTR]], i64 %[[IDX]]


// Reverse the grid loop that tiling generates. Only the grid loop's logical
// iteration number is reversed.
llvm.func @reverse_grid_loop(%baseptr: !llvm.ptr, %tc: i32, %ts: i32) -> () {
  %canonloop = omp.new_cli
  %grid = omp.new_cli
  %intratile = omp.new_cli
  omp.canonical_loop(%canonloop) %iv : i32 in range(%tc) {
    %ptr = llvm.getelementptr inbounds %baseptr[%iv] : (!llvm.ptr, i32) -> !llvm.ptr, f32
    %val = llvm.mlir.constant(42.0 : f32) : f32
    llvm.store %val, %ptr : f32, !llvm.ptr
    omp.terminator
  }
  omp.tile (%grid, %intratile) <- (%canonloop) sizes(%ts : i32)
  omp.reverse <- (%grid)
  llvm.return
}

// CHECK-LABEL: define void @reverse_grid_loop(
// CHECK-SAME:      ptr %[[BASEPTR:.+]], i32 %[[TC:.+]], i32 %[[TS:.+]]) {
// CHECK:         %[[FLOOR_IV:.+]] = phi i32 [ 0, %{{.+}} ], [ %{{.+}}, %{{.+}} ]
// CHECK:         icmp ult i32 %[[FLOOR_IV]], %[[FLOOR_TC:.+]]
// CHECK:         %[[LAST:.+]] = sub nuw i32 %[[FLOOR_TC]], 1
// CHECK-NEXT:    %[[REVIV:.+]] = sub nuw i32 %[[LAST]], %[[FLOOR_IV]]
// CHECK:         %[[TILE_IV:.+]] = phi i32 [ 0, %{{.+}} ], [ %{{.+}}, %{{.+}} ]
// CHECK:         %[[SCALE:.+]] = mul nuw i32 %[[TS]], %[[REVIV]]
// CHECK-NEXT:    %[[SHIFT:.+]] = add nuw i32 %[[SCALE]], %[[TILE_IV]]
// CHECK:         %[[IDX:.+]] = sext i32 %[[SHIFT]] to i64
// CHECK-NEXT:    getelementptr inbounds [4 x i8], ptr %[[BASEPTR]], i64 %[[IDX]]
