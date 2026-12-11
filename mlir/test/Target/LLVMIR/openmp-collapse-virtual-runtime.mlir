// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s --check-prefix=VIRTUAL
// RUN: mlir-translate -mlir-to-llvmir -split-input-file -openmp-disable-virtual-collapse %s | FileCheck %s --check-prefix=OFF --implicit-check-not=omp_collapsed.init

// Reuse the frozen counts in the scheduled total and loop bounds;
// decoding also uses the frozen inner count.
// VIRTUAL-LABEL: define void @runtime_static(
// VIRTUAL: [[RAW_OUTER:%omp_loop.tripcount]] = select i1
// VIRTUAL: [[RAW_INNER:%omp_loop.tripcount[0-9]+]] = select i1
// VIRTUAL: [[OUTER_COUNT:%[^ ,]+]] = freeze i32 [[RAW_OUTER]]{{$}}
// VIRTUAL-NEXT: [[INNER_COUNT:%[^ ,]+]] = freeze i32 [[RAW_INNER]]{{$}}
// VIRTUAL-NEXT: [[TOTAL:%[^ ,]+]] = mul nuw i32 [[OUTER_COUNT]], [[INNER_COUNT]]{{$}}
// VIRTUAL: [[UB:%[^ ,]+]] = sub i32 [[TOTAL]], 1{{$}}
// VIRTUAL: store i32 [[UB]], ptr %p.upperbound,
// VIRTUAL: call void @__kmpc_for_static_init_4u
// VIRTUAL: [[LB:%[^ ,]+]] = load i32, ptr %p.lowerbound,
// VIRTUAL: [[RUNTIME_UB:%[^ ,]+]] = load i32, ptr %p.upperbound,
// VIRTUAL: [[DIFF:%[^ ,]+]] = sub i32 [[RUNTIME_UB]], [[LB]]{{$}}
// VIRTUAL-NEXT: [[COUNT:%[^ ,]+]] = add i32 [[DIFF]], 1{{$}}
// VIRTUAL: omp_collapsed.init:
// VIRTUAL-NEXT: [[BEGIN:%[^ ,]+]] = add i32 [[LB]], 0{{$}}
// VIRTUAL-NEXT: [[RANGE_COUNT:%[^ ,]+]] = add i32 [[COUNT]], 0{{$}}
// VIRTUAL-NEXT: [[NONEMPTY:%[^ ,]+]] = icmp ne i32 [[RANGE_COUNT]], 0{{$}}
// VIRTUAL-NEXT: br i1 [[NONEMPTY]], label %omp_collapsed.decode, label %[[EXIT:[^ ,]+]]{{$}}
// VIRTUAL: omp_collapsed.decode:
// VIRTUAL-NEXT: [[START:%[^ ,]+]] = urem i32 [[BEGIN]], [[INNER_COUNT]]{{$}}
// VIRTUAL-NEXT: [[ROW:%[^ ,]+]] = udiv i32 [[BEGIN]], [[INNER_COUNT]]{{$}}
// VIRTUAL-NEXT: [[INITIAL:%[^ ,]+]] = add i32 [[RANGE_COUNT]], [[START]]{{$}}
// VIRTUAL: [[OUTER:%[^ ,]+]] = phi i32 [ [[ROW]],
// VIRTUAL-NEXT: [[REMAINING:%[^ ,]+]] = phi i32 [ [[INITIAL]],
// VIRTUAL-NEXT: [[ROW_START:%[^ ,]+]] = phi i32 [ [[START]],
// VIRTUAL: icmp ult i32 [[OUTER]], [[OUTER_COUNT]]{{$}}
// VIRTUAL: [[I_MUL:%[^ ,]+]] = mul i32 [[OUTER]], 1{{$}}
// VIRTUAL-NEXT: [[I:%[^ ,]+]] = add i32 [[I_MUL]], 0{{$}}
// VIRTUAL: [[FINAL:%[^ ,]+]] = icmp ule i32 [[REMAINING]], [[INNER_COUNT]]{{$}}
// VIRTUAL-NEXT: [[STOP:%[^ ,]+]] = select i1 [[FINAL]], i32 [[REMAINING]], i32 [[INNER_COUNT]]{{$}}
// VIRTUAL: [[INNER:%[^ ,]+]] = phi i32 [ [[ROW_START]], %omp_collapsed.row.preheader ]
// VIRTUAL: icmp ult i32 [[INNER]], [[STOP]]{{$}}
// VIRTUAL: [[J_MUL:%[^ ,]+]] = mul i32 [[INNER]], 1{{$}}
// VIRTUAL-NEXT: [[J:%[^ ,]+]] = add i32 [[J_MUL]], 0{{$}}
// VIRTUAL: call void @consume(i32 [[I]], i32 [[J]])
// VIRTUAL: omp_collapsed.row.done:
// VIRTUAL-NEXT: br i1 [[FINAL]], label %[[EXIT]], label %{{[^ ,]+}}{{$}}
// VIRTUAL: sub nuw i32 [[REMAINING]], [[INNER_COUNT]]{{$}}
// VIRTUAL: [[EXIT]]:
// VIRTUAL: call void @__kmpc_for_static_fini
// VIRTUAL: [[MIDDLE_COUNT:%[^ ,]+]] = freeze i32 %omp_loop.tripcount{{[0-9]+}}{{$}}
// VIRTUAL-NEXT: [[PREFIX:%[^ ,]+]] = mul nuw i32 3, [[MIDDLE_COUNT]]{{$}}
// VIRTUAL-NEXT: [[TOTAL3:%[^ ,]+]] = mul nuw i32 [[PREFIX]], 4{{$}}
// VIRTUAL: [[UPPER3:%[^ ,]+]] = sub i32 [[TOTAL3]], 1{{$}}
// VIRTUAL-NEXT: store i32 [[UPPER3]], ptr [[UPPER3_ADDR:%p.upperbound[^ ,]*]],
// VIRTUAL: call void @__kmpc_for_static_init_4u({{.*}}ptr [[UPPER3_ADDR]],
// VIRTUAL: call void @consume(
// VIRTUAL: call void @__kmpc_for_static_fini
// VIRTUAL: ret void
// OFF-LABEL: define void @runtime_static(
// OFF: call void @__kmpc_for_static_init_4u
// OFF: omp_collapsed.body:
// OFF-NEXT: [[FLAT:%[^ ,]+]] = add i32 %omp_collapsed.iv, %{{[^ ,]+}}{{$}}
// OFF-NEXT: {{.*}} = urem i32 [[FLAT]], [[RADIX:%[^ ,]+]]{{$}}
// OFF-NEXT: {{.*}} = udiv i32 [[FLAT]], [[RADIX]]{{$}}
// OFF: call void @consume
// OFF: call void @__kmpc_for_static_fini
// OFF: call void @__kmpc_for_static_init_4u
// OFF: call void @consume(
// OFF: call void @__kmpc_for_static_fini
// OFF: ret void
llvm.func @runtime_static(%n: i32, %m: i32) {
  %zero = llvm.mlir.constant(0 : i32) : i32
  %one = llvm.mlir.constant(1 : i32) : i32
  omp.wsloop schedule(static) {
    omp.loop_nest (%i, %j) : i32 = (%zero, %zero) to (%n, %m)
        step (%one, %one) collapse(2) {
      llvm.call @consume(%i, %j) : (i32, i32) -> ()
      omp.yield
    }
  }
  // A nonzero final extent lets the prefix multiplication carry nuw.
  %three = llvm.mlir.constant(3 : i32) : i32
  %four = llvm.mlir.constant(4 : i32) : i32
  omp.wsloop schedule(static) {
    omp.loop_nest (%i, %j, %k) : i32 = (%zero, %zero, %zero) to (%three, %n, %four)
        step (%one, %one, %one) collapse(3) {
      llvm.call @consume(%i, %j) : (i32, i32) -> ()
      omp.yield
    }
  }
  llvm.return
}
llvm.func @consume(i32, i32)

// Schedule floor iterations while each tile keeps its partial source extent.
// VIRTUAL-LABEL: define void @runtime_tiled(
// VIRTUAL: [[REM_I:%[^ ,]+]] = urem i32 %{{[^ ,]+}}, 2{{$}}
// VIRTUAL: [[REM_J:%[^ ,]+]] = urem i32 %{{[^ ,]+}}, 2{{$}}
// VIRTUAL: [[OUTER:%[^ ,]+]] = freeze i32 %omp_floor0.tripcount{{$}}
// VIRTUAL-NEXT: [[INNER:%[^ ,]+]] = freeze i32 %omp_floor1.tripcount{{$}}
// VIRTUAL-NEXT: [[TOTAL:%[^ ,]+]] = mul nuw i32 [[OUTER]], [[INNER]]{{$}}
// VIRTUAL: sub i32 [[TOTAL]], 1{{$}}
// VIRTUAL: call void @__kmpc_for_static_init_4u
// VIRTUAL: omp_collapsed.decode:
// VIRTUAL-NEXT: [[START:%[^ ,]+]] = urem i32 %omp_collapsed.range.begin, [[INNER]]{{$}}
// VIRTUAL-NEXT: [[ROW:%[^ ,]+]] = udiv i32 %omp_collapsed.range.begin, [[INNER]]{{$}}
// VIRTUAL: [[FLOOR_I:%[^ ,]+]] = phi i32 [ [[ROW]], %omp_collapsed.decode ]
// VIRTUAL: [[ROW_START:%[^ ,]+]] = phi i32 [ [[START]], %omp_collapsed.decode ]
// VIRTUAL: icmp ult i32 [[FLOOR_I]], [[OUTER]]{{$}}
// VIRTUAL: phi i32 [ [[ROW_START]], %omp_collapsed.row.preheader ]
// VIRTUAL: [[STOP_I:%[^ ,]+]] = select i1 {{.*}}, i32 [[REM_I]], i32 2{{$}}
// VIRTUAL: [[STOP_J:%[^ ,]+]] = select i1 {{.*}}, i32 [[REM_J]], i32 2{{$}}
// VIRTUAL: icmp ult i32 %omp_tile0.iv, [[STOP_I]]{{$}}
// VIRTUAL: icmp ult i32 %omp_tile1.iv, [[STOP_J]]{{$}}
// VIRTUAL: call void @consume(i32 {{.*}}, i32 {{.*}})
// VIRTUAL: call void @__kmpc_for_static_fini
// OFF-LABEL: define void @runtime_tiled(
// OFF: omp_collapsed.body:
// OFF: urem i32
// OFF: udiv i32
// OFF: call void @consume
llvm.func @runtime_tiled(%n: i32, %m: i32) {
  %zero = llvm.mlir.constant(0 : i32) : i32
  %one = llvm.mlir.constant(1 : i32) : i32
  omp.wsloop schedule(static) {
    omp.loop_nest (%i, %j) : i32 = (%zero, %zero) to (%n, %m)
        step (%one, %one) collapse(2) tiles(2, 2) {
      llvm.call @consume(%i, %j) : (i32, i32) -> ()
      omp.yield
    }
  }
  llvm.return
}

// -----

// Collapse the three floor loops and preserve the innermost tile loop's bound.
// VIRTUAL-LABEL: define void @runtime_tiled_3d(
// VIRTUAL: [[COMPLETE:%[^ ,]+]] = udiv i32 [[K_COUNT:%[^ ,]+]], 4{{$}}
// VIRTUAL-NEXT: [[REM:%[^ ,]+]] = urem i32 [[K_COUNT]], 4{{$}}
// VIRTUAL: [[I:%[^ ]+]] = freeze i32 %omp_floor0.tripcount
// VIRTUAL-NEXT: [[J:%[^ ]+]] = freeze i32 %omp_floor1.tripcount
// VIRTUAL-NEXT: [[K:%[^ ]+]] = freeze i32 %omp_floor2.tripcount
// VIRTUAL-NEXT: [[PART:%[^ ]+]] = mul i32 [[I]], [[J]]
// VIRTUAL-NEXT: [[TOTAL:%[^ ]+]] = mul nuw i32 [[PART]], [[K]]
// VIRTUAL: [[UPPER:%[^ ,]+]] = sub i32 [[TOTAL]], 1{{$}}
// VIRTUAL-NEXT: store i32 [[UPPER]], ptr %p.upperbound,
// VIRTUAL: call void @__kmpc_for_static_init_4u({{.*}}ptr %p.upperbound,
// VIRTUAL: omp_collapsed.decode:
// VIRTUAL-NEXT: [[K_START:%[^ ,]+]] = urem i32 %omp_collapsed.range.begin, [[K]]{{$}}
// VIRTUAL-NEXT: [[ROW:%[^ ]+]] = udiv i32 %omp_collapsed.range.begin, [[K]]
// VIRTUAL-NEXT: urem i32 [[ROW]], [[J]]
// VIRTUAL-NEXT: [[OUTER_START:%[^ ,]+]] = udiv i32 [[ROW]], [[J]]{{$}}
// VIRTUAL: %omp_floor0.iv = phi i32 [ [[OUTER_START]], %omp_collapsed.decode ],
// VIRTUAL: icmp ult i32 %omp_floor0.iv, [[I]]{{$}}
// VIRTUAL: [[FIRST:%[^ ,]+]] = icmp eq i32 %omp_collapsed.row.remaining.0, %omp_collapsed.row.remaining{{$}}
// VIRTUAL-NEXT: [[K_RESET:%[^ ,]+]] = select i1 [[FIRST]], i32 [[K_START]], i32 0{{$}}
// VIRTUAL: %omp_collapsed.row.start.2.1 = phi i32 [ [[K_RESET]], %{{[^ ,]+}} ],
// VIRTUAL: icmp ult i32 %omp_floor1.iv, [[J]]{{$}}
// VIRTUAL: [[PARTIAL:%[^ ,]+]] = icmp eq i32 %omp_floor2.iv, [[COMPLETE]]{{$}}
// VIRTUAL-NEXT: [[STOP:%[^ ,]+]] = select i1 [[PARTIAL]], i32 [[REM]], i32 4{{$}}
// VIRTUAL: icmp ult i32 %omp_tile2.iv, [[STOP]]{{$}}
// VIRTUAL: call void @consume3(
// VIRTUAL: add nuw i32 %omp_floor1.iv, 1{{$}}
// VIRTUAL: call void @__kmpc_for_static_fini
// VIRTUAL: ret void
// OFF-LABEL: define void @runtime_tiled_3d(
// OFF: [[PART:%[^ ,]+]] = mul{{( nuw)?}} i32 %omp_floor0.tripcount, %omp_floor1.tripcount{{$}}
// OFF-NEXT: [[TOTAL:%[^ ,]+]] = mul nuw i32 [[PART]], %omp_floor2.tripcount{{$}}
// OFF: [[UPPER:%[^ ,]+]] = sub i32 [[TOTAL]], 1{{$}}
// OFF-NEXT: store i32 [[UPPER]], ptr %p.upperbound,
// OFF: call void @__kmpc_for_static_init_4u
// OFF: omp_collapsed.body:
// OFF: urem i32
// OFF: udiv i32
// OFF: call void @consume3(
// OFF: call void @__kmpc_for_static_fini
// OFF: ret void
module attributes {omp.integer_wrap_around = #omp.integer_wrap_around<integer_wrap_around = false>} {
  llvm.func @runtime_tiled_3d(%n: i32, %m: i32, %p: i32) {
    %zero = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    omp.wsloop schedule(static) {
      omp.loop_nest (%i, %j, %k) : i32 = (%zero, %zero, %zero) to (%n, %m, %p)
          step (%one, %one, %one) collapse(3) tiles(2, 3, 4) {
        llvm.call @consume3(%i, %j, %k) : (i32, i32, i32) -> ()
        omp.yield
      }
    }
    llvm.return
  }
  llvm.func @consume3(i32, i32, i32)
}

// -----

// Freeze the counts in the outlined body and skip the trailing unit factor.
// VIRTUAL-LABEL: define void @runtime_parallel(
// VIRTUAL: call void {{.*}}@__kmpc_fork_call(
// VIRTUAL-LABEL: define internal void @runtime_parallel
// VIRTUAL: [[RAW_OUTER:%omp_loop.tripcount]] = select i1
// VIRTUAL: [[RAW_MIDDLE:%omp_loop.tripcount[0-9]+]] = select i1
// VIRTUAL: [[OUTER:%[^ ,]+]] = freeze i32 [[RAW_OUTER]]{{$}}
// VIRTUAL-NEXT: [[MIDDLE:%[^ ,]+]] = freeze i32 [[RAW_MIDDLE]]{{$}}
// VIRTUAL-NEXT: [[TOTAL:%[^ ,]+]] = mul nuw i32 [[OUTER]], [[MIDDLE]]{{$}}
// VIRTUAL-NOT: = mul
// VIRTUAL: [[UPPER:%[^ ,]+]] = sub i32 [[TOTAL]], 1{{$}}
// VIRTUAL-NEXT: store i32 [[UPPER]], ptr %p.upperbound,
// VIRTUAL: call void @__kmpc_for_static_init_4u({{.*}}ptr %p.upperbound,
// VIRTUAL: call void @__kmpc_for_static_fini
// VIRTUAL: omp_collapsed.decode:
// VIRTUAL-NEXT: urem i32 %omp_collapsed.range.begin, [[MIDDLE]]{{$}}
// VIRTUAL-NEXT: [[ROW:%[^ ,]+]] = udiv i32 %omp_collapsed.range.begin, [[MIDDLE]]{{$}}
// VIRTUAL: [[IV:%[^ ,]+]] = phi i32 [ [[ROW]], %omp_collapsed.decode ]
// VIRTUAL-NEXT: %omp_collapsed.row.remaining.0 = phi i32 [ %omp_collapsed.range.count, %omp_collapsed.decode ],
// VIRTUAL: icmp ult i32 [[IV]], [[OUTER]]{{$}}
// VIRTUAL: [[MIDDLE_IV:%[^ ,]+]] = phi i32 [ %omp_collapsed.row.start.1.0,
// VIRTUAL: icmp ult i32 [[MIDDLE_IV]], [[MIDDLE]]{{$}}
// VIRTUAL: call void @consume
// OFF-LABEL: define void @runtime_parallel(
// OFF: call void {{.*}}@__kmpc_fork_call(
// OFF-LABEL: define internal void @runtime_parallel
// OFF: [[M_COUNT:%omp_loop.tripcount[0-9]+]] = select i1
// OFF: call void @__kmpc_for_static_init_4u
// OFF: call void @__kmpc_for_static_fini
// OFF: omp_collapsed.body:
// OFF: urem i32 [[ROW:%[^ ,]+]], [[M_COUNT]]{{$}}
// OFF-NEXT: {{%[^ ,]+}} = udiv i32 [[ROW]], [[M_COUNT]]{{$}}
// OFF: call void @consume
llvm.func @runtime_parallel(%n: i32, %m: i32) {
  %zero = llvm.mlir.constant(0 : i32) : i32
  %one = llvm.mlir.constant(1 : i32) : i32
  omp.parallel {
    omp.wsloop schedule(static) {
      omp.loop_nest (%i, %j, %k) : i32 = (%zero, %zero, %zero) to (%n, %m, %one)
          step (%one, %one, %one) collapse(3) {
        llvm.call @consume(%i, %j) : (i32, i32) -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}
llvm.func @consume(i32, i32)

// -----

// Reuse the frozen inner count in an outlined two-loop nest's row limit.
// VIRTUAL-LABEL: define void @runtime_parallel_2d(
// VIRTUAL: call void {{.*}}@__kmpc_fork_call(
// VIRTUAL-LABEL: define internal void @runtime_parallel_2d
// VIRTUAL: [[RAW_OUTER:%omp_loop.tripcount]] = select i1
// VIRTUAL: [[RAW_INNER:%omp_loop.tripcount[0-9]+]] = select i1
// VIRTUAL: [[OUTER:%[^ ,]+]] = freeze i32 [[RAW_OUTER]]{{$}}
// VIRTUAL-NEXT: [[INNER:%[^ ,]+]] = freeze i32 [[RAW_INNER]]{{$}}
// VIRTUAL-NEXT: [[TOTAL:%[^ ,]+]] = mul nuw i32 [[OUTER]], [[INNER]]{{$}}
// VIRTUAL: [[UPPER:%[^ ,]+]] = sub i32 [[TOTAL]], 1{{$}}
// VIRTUAL-NEXT: store i32 [[UPPER]], ptr %p.upperbound,
// VIRTUAL: call void @__kmpc_for_static_init_4u({{.*}}ptr %p.upperbound,
// VIRTUAL: call void @__kmpc_for_static_fini
// VIRTUAL: omp_collapsed.decode:
// VIRTUAL-NEXT: urem i32 %omp_collapsed.range.begin, [[INNER]]{{$}}
// VIRTUAL-NEXT: [[ROW:%[^ ,]+]] = udiv i32 %omp_collapsed.range.begin, [[INNER]]{{$}}
// VIRTUAL: [[OUTER_IV:%[^ ,]+]] = phi i32 [ [[ROW]], %omp_collapsed.decode ]
// VIRTUAL: icmp ult i32 [[OUTER_IV]], [[OUTER]]{{$}}
// VIRTUAL: [[FINAL:%[^ ,]+]] = icmp ule i32 %omp_collapsed.row.remaining.0, [[INNER]]{{$}}
// VIRTUAL-NEXT: [[STOP:%[^ ,]+]] = select i1 [[FINAL]], i32 %omp_collapsed.row.remaining.0, i32 [[INNER]]{{$}}
// VIRTUAL: [[INNER_IV:%[^ ,]+]] = phi i32 [ %omp_collapsed.row.start.1.0,
// VIRTUAL: icmp ult i32 [[INNER_IV]], [[STOP]]{{$}}
// VIRTUAL: call void @consume
// OFF-LABEL: define void @runtime_parallel_2d(
// OFF: call void {{.*}}@__kmpc_fork_call(
// OFF-LABEL: define internal void @runtime_parallel_2d
// OFF: call void @__kmpc_for_static_init_4u
// OFF: call void @__kmpc_for_static_fini
// OFF: omp_collapsed.body:
// OFF: urem i32
// OFF-NEXT: {{.*}} = udiv i32
// OFF: call void @consume
llvm.func @runtime_parallel_2d(%n: i32, %m: i32) {
  %zero = llvm.mlir.constant(0 : i32) : i32
  %one = llvm.mlir.constant(1 : i32) : i32
  omp.parallel {
    omp.wsloop schedule(static) {
      omp.loop_nest (%i, %j) : i32 = (%zero, %zero) to (%n, %m)
          step (%one, %one) collapse(2) {
        llvm.call @consume(%i, %j) : (i32, i32) -> ()
        omp.yield
      }
    }
    omp.terminator
  }
  llvm.return
}
llvm.func @consume(i32, i32)

// -----

// Block-argument PHIs get their incoming values after the loop is translated.
// Reuse one frozen inclusive count in scheduling and the outer comparison.
// Keep nsw only for the constant inner count.
// VIRTUAL-LABEL: define void @pending_bound(
// VIRTUAL: phi i32
// VIRTUAL: [[RAW_COUNT:%[^ ,]+]] = select i1 {{.*}}, i32 0, i32 {{.*}}
// VIRTUAL: [[STABLE_COUNT:%[^ ,]+]] = freeze i32 [[RAW_COUNT]]{{$}}
// VIRTUAL-NEXT: [[TOTAL:%[^ ,]+]] = mul nuw i32 [[STABLE_COUNT]], 5{{$}}
// VIRTUAL: [[UPPER:%[^ ,]+]] = sub i32 [[TOTAL]], 1{{$}}
// VIRTUAL-NEXT: store i32 [[UPPER]], ptr %p.upperbound,
// VIRTUAL: call void @__kmpc_for_static_init_4u({{.*}}ptr %p.upperbound,
// VIRTUAL: omp_collapsed.decode:
// VIRTUAL-NEXT: urem i32 %omp_collapsed.range.begin, 5{{$}}
// VIRTUAL-NEXT: [[ROW:%[^ ,]+]] = udiv i32 %omp_collapsed.range.begin, 5{{$}}
// VIRTUAL: [[OUTER:%[^ ,]+]] = phi i32 [ [[ROW]], %omp_collapsed.decode ]
// VIRTUAL: icmp ult i32 [[OUTER]], [[STABLE_COUNT]]{{$}}
// VIRTUAL: [[FINAL:%[^ ,]+]] = icmp ule i32 %omp_collapsed.row.remaining.0, 5{{$}}
// VIRTUAL-NEXT: [[STOP:%[^ ,]+]] = select i1 [[FINAL]], i32 %omp_collapsed.row.remaining.0, i32 5{{$}}
// VIRTUAL: [[INNER_IV:%[^ ,]+]] = phi i32
// VIRTUAL: icmp ult i32 [[INNER_IV]], [[STOP]]{{$}}
// VIRTUAL: call void @consume
// VIRTUAL: add nuw nsw i32 [[INNER_IV]], 1{{$}}
// VIRTUAL: add nuw i32 [[OUTER]], 1{{$}}
// OFF-LABEL: define void @pending_bound(
// OFF: call void @__kmpc_for_static_init_4u
// OFF: call void @consume
module attributes {omp.integer_wrap_around = #omp.integer_wrap_around<integer_wrap_around = false>} {
  llvm.func @pending_bound(%which: i1, %n: i32, %m: i32) {
    %one = llvm.mlir.constant(1 : i32) : i32
    %three = llvm.mlir.constant(3 : i32) : i32
    %five = llvm.mlir.constant(5 : i32) : i32
    llvm.cond_br %which, ^left, ^right
  ^left:
    %masked_n = llvm.and %n, %three : i32
    llvm.br ^merge(%masked_n : i32)
  ^right:
    %masked_m = llvm.and %m, %three : i32
    llvm.br ^merge(%masked_m : i32)
  ^merge(%bound: i32):
    omp.wsloop schedule(static) {
      omp.loop_nest (%i, %j) : i32 = (%one, %one) to (%bound, %five)
          inclusive step (%one, %one) collapse(2) {
        llvm.call @consume(%i, %j) : (i32, i32) -> ()
        omp.yield
      }
    }
    llvm.return
  }
  llvm.func @consume(i32, i32)
}
