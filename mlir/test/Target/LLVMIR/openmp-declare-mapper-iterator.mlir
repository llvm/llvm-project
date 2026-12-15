// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s

// A declare_mapper map clause with an iterator modifier yields one
// bounds-described omp.map.info per iteration: the array base stays in
// var_ptr and bounds select the mapped element, the same shape used for an
// ordinary array-section map. Each iteration is pushed at runtime via
// __tgt_push_mapper_component since the trip count is not statically known.
//
// As for statically-known members, the iterated elements are grouped under a
// parent component via MEMBER_OF. When the mapper does not map the variable
// itself, a storage-only parent is synthesized that spans exactly the
// elements the iterators expand to (its begin/end are the runtime min/max
// over a pre-pass of the iterations) and is skipped when every iterator has a
// zero trip count. It is pushed first; each element is then pushed with the
// array base as its base pointer, MEMBER_OF(1) in its map type, and a size
// derived from its bounds.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_with_iterator : !llvm.struct<"mapper_type", (array<10 x i32>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c9 = llvm.mlir.constant(9 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %it = omp.iterator(%iv: i64) = (%c0 to %c9 step %c1) {
      %field = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"mapper_type", (array<10 x i32>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<10 x i32>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_mapper_iterator(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"mapper_type", (array<10 x i32>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_with_iterator) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define void @target_data_mapper_iterator
// CHECK: call void @__tgt_target_data_begin_mapper(ptr @{{.*}}, i64 -1, i32 1, ptr %{{.*}}, ptr %{{.*}}, ptr @.offload_sizes, ptr @.offload_maptypes, ptr @.offload_mapnames, ptr %.offload_mappers)

// CHECK-LABEL: define internal void @.omp_mapper.mapper_with_iterator
// The span accumulators live in the entry block.
// CHECK-NEXT: entry:
// CHECK-NEXT: %omp.iterparent.begin = alloca i64
// CHECK-NEXT: %omp.iterparent.end = alloca i64
//
// Pre-pass over the iterations: min element address / max element end.
// CHECK: store i64 -1, ptr %omp.iterparent.begin
// CHECK: store i64 0, ptr %omp.iterparent.end
// CHECK: omp_mapper.iterspan.body:
// CHECK: %[[SBEGIN:.*]] = ptrtoint ptr %{{.*}} to i64
// CHECK: %[[SEND:.*]] = add i64 %[[SBEGIN]], %{{.*}}
// CHECK: call i64 @llvm.umin.i64(i64 %{{.*}}, i64 %[[SBEGIN]])
// CHECK: call i64 @llvm.umax.i64(i64 %{{.*}}, i64 %[[SEND]])
//
// Storage-only parent spanning [min, max), pushed only if the iterator has a
// non-zero trip count (folds to true here). The parent's begin is the span
// start and its size the span length, not the whole variable.
// CHECK: omp.it.cont:
// CHECK: %[[PBEGIN:.*]] = inttoptr i64 %[[PB:.*]] to ptr
// CHECK: %[[PSIZE:.*]] = sub i64 %{{.*}}, %[[PB]]
// CHECK: br i1 true, label %omp.iterparent.push, label %omp.iterparent.cont
// CHECK: omp.iterparent.push:
// CHECK: %omp.maptype = phi i64 [ 0, %omp.type.alloc ], [ 0, %omp.type.to ], [ 0, %omp.type.from ], [ 0, %omp.type.to.else ]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %omp.arraymap.ptrcurrent, ptr %[[PBEGIN]], i64 %[[PSIZE]], i64 %omp.maptype.with.modifiers, ptr @{{.*}})
//
// The component count is read after the conditional push; subtracting one
// gives the MEMBER_OF base whether or not the parent was pushed.
// CHECK: omp.iterparent.cont:
// CHECK: %[[NUM:.*]] = call i64 @__tgt_mapper_num_components(ptr %{{.*}})
// CHECK: %[[BASE:.*]] = sub i64 %[[NUM]], 1
// CHECK: %[[SHIFTED:.*]] = shl i64 %[[BASE]], 48
//
// CHECK: omp_mapper.iterator.cond:
// CHECK: %[[CMP:.*]] = icmp ult i64 %{{.*}}, 10
// CHECK: br i1 %[[CMP]], label %omp_mapper.iterator.body, label %omp_mapper.iterator.exit
//
// The field GEP (struct index 0) is computed once per iteration, then the
// bounds' lower_bound selects the element within it via an array GEP. The
// size is (ub - lb + 1) * sizeof(i32) and the map type carries MEMBER_OF(1)
// (1 << 48) | TOFROM (3) shifted by the number of pre-existing components.
// CHECK: omp_mapper.iterator.body:
// CHECK: %[[FIELD:.*]] = getelementptr %mapper_type, ptr %omp.arraymap.ptrcurrent, i32 0, i32 0
// CHECK: %[[ELEM:.*]] = getelementptr inbounds [10 x i32], ptr %[[FIELD]], i64 0, i64 %[[IV:.*]]
// CHECK: %[[EXT:.*]] = sub i64 %[[IV]], %[[IV]]
// CHECK: %[[CNT:.*]] = add i64 %[[EXT]], 1
// CHECK: %[[CNT1:.*]] = mul i64 1, %[[CNT]]
// CHECK: %[[SIZE:.*]] = mul i64 %[[CNT1]], 4
// CHECK: add nuw i64 281474976710659, %[[SHIFTED]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[FIELD]], ptr %[[ELEM]], i64 %[[SIZE]], i64 %{{.*}}, ptr null)

// -----

// The iterated locator's mapper (its own `mapper(...)` on the yielded
// omp.map.info) must still be invoked for each element, the same as a
// statically-known member with a mapper.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @inner_mapper : !llvm.struct<"inner", (i32)> {
  ^bb0(%arg: !llvm.ptr):
    %m = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"inner", (i32)>) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    omp.declare_mapper.info map_entries(%m : !llvm.ptr)
  }

  omp.declare_mapper @outer_mapper_with_iterator : !llvm.struct<"outer", (array<2 x struct<"inner", (i32)>>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %it = omp.iterator(%iv: i64) = (%c0 to %c1 step %c1) {
      %field = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"outer", (array<2 x struct<"inner", (i32)>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<2 x struct<"inner", (i32)>>) map_clauses(tofrom) capture(ByRef) mapper(@inner_mapper) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_outer_mapper_iterator(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"outer", (array<2 x struct<"inner", (i32)>>)>) map_clauses(tofrom) capture(ByRef) mapper(@outer_mapper_with_iterator) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.outer_mapper_with_iterator
// CHECK: omp_mapper.iterator.body:
// CHECK: %[[FIELD2:.*]] = getelementptr %outer, ptr %omp.arraymap.ptrcurrent, i32 0, i32 0
// CHECK: %[[ELEM2:.*]] = getelementptr inbounds [2 x %inner], ptr %[[FIELD2]], i64 0, i64 %{{.*}}
// CHECK: call void @.omp_mapper.inner_mapper(ptr %{{.*}}, ptr %[[FIELD2]], ptr %[[ELEM2]], i64 %{{.*}}, i64 %{{.*}}, ptr null)

// -----

// The per-iteration size comes from the bounds, so a multi-dimensional
// element (one bound per dimension) and a section (ub > lb) are sized
// correctly: 1 and 2 elements respectively, times sizeof(i32).

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_multidim_and_section : !llvm.struct<"s", (array<4 x array<3 x i32>>, array<8 x i32>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c2 = llvm.mlir.constant(2 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    // v%a(2, i) for i = 1..4 (0-based: a(1, iv))
    %it0 = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %field = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s", (array<4 x array<3 x i32>>, array<8 x i32>)>
      %b0 = omp.map.bounds lower_bound(%c1 : i64) upper_bound(%c1 : i64) extent(%c3 : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %b1 = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c2 : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<4 x array<3 x i32>>) map_clauses(tofrom) capture(ByRef) bounds(%b0, %b1) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    // v%c(2*j-1 : 2*j) for j = 1..4 (0-based: c(2*iv : 2*iv+1))
    %it1 = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %field = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s", (array<4 x array<3 x i32>>, array<8 x i32>)>
      %lb = llvm.mul %iv, %c2 : i64
      %ub = llvm.add %lb, %c1 : i64
      %b = omp.map.bounds lower_bound(%lb : i64) upper_bound(%ub : i64) extent(%c2 : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<8 x i32>) map_clauses(tofrom) capture(ByRef) bounds(%b) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_iterated(%it0, %it1 : !omp.iterated<!llvm.ptr>, !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_multidim_and_section(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s", (array<4 x array<3 x i32>>, array<8 x i32>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_multidim_and_section) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_multidim_and_section
// Two iterator clauses: one pre-pass loop each, then their spans are merged
// (each folded in only if that iterator has trips) into one storage parent.
// CHECK: omp_mapper.iterspan.body:
// CHECK: omp_mapper.iterspan.body{{[0-9]+}}:
// CHECK: omp.it.cont{{[0-9]+}}:
// CHECK: %[[MIN:.*]] = call i64 @llvm.umin.i64(i64 %{{.*}}, i64 %{{.*}})
// CHECK: %[[MAX:.*]] = call i64 @llvm.umax.i64(i64 %{{.*}}, i64 %{{.*}})
// CHECK: %[[PBEGIN:.*]] = inttoptr i64 %[[PB:.*]] to ptr
// CHECK: %[[PSIZE:.*]] = sub i64 %{{.*}}, %[[PB]]
// CHECK: omp.iterparent.push:
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %omp.arraymap.ptrcurrent, ptr %[[PBEGIN]], i64 %[[PSIZE]], i64 %{{.*}}, ptr @{{.*}})
//
// a(2, i): two bounds, each with ub == lb, so (1 * 1) * 4 bytes. The constant
// first-dimension factor folds away; the innermost element size (i32) is
// used, not the size of the inner array.
// CHECK: omp_mapper.iterator.body:
// CHECK: %[[A:.*]] = getelementptr %s, ptr %omp.arraymap.ptrcurrent, i32 0, i32 0
// CHECK: %[[AELEM:.*]] = getelementptr inbounds [4 x [3 x i32]], ptr %[[A]], i64 0, i64 %[[AIV:.*]], i64 1
// CHECK: %[[AEXT:.*]] = sub i64 %[[AIV]], %[[AIV]]
// CHECK: %[[ACNT:.*]] = add i64 %[[AEXT]], 1
// CHECK: %[[ACNT1:.*]] = mul i64 1, %[[ACNT]]
// CHECK: %[[ASIZE:.*]] = mul i64 %[[ACNT1]], 4
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[A]], ptr %[[AELEM]], i64 %[[ASIZE]], i64 %{{.*}}, ptr null)
//
// c(2*j-1 : 2*j): one bound with ub = lb + 1, so (ub - lb + 1) * 4 bytes.
// CHECK: omp_mapper.iterator.body{{[0-9]+}}:
// CHECK: %[[C:.*]] = getelementptr %s, ptr %omp.arraymap.ptrcurrent, i32 0, i32 1
// CHECK: %[[CELEM:.*]] = getelementptr inbounds [8 x i32], ptr %[[C]], i64 0, i64 %[[CLB:.*]]
// CHECK: %[[CEXT:.*]] = sub i64 %{{.*}}, %[[CLB]]
// CHECK: %[[CCNT:.*]] = add i64 %[[CEXT]], 1
// CHECK: %[[CCNT1:.*]] = mul i64 1, %[[CCNT]]
// CHECK: %[[CSIZE:.*]] = mul i64 %[[CCNT1]], 4
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[C]], ptr %[[CELEM]], i64 %[[CSIZE]], i64 %{{.*}}, ptr null)

// -----

// When the mapper maps other members of the variable but not the variable
// itself, the static members already have a partial parent. The runtime maps
// components in order and rejects a later one that extends an earlier
// mapping, so rather than pushing a second parent for the iterated elements,
// that partial parent is widened to also cover their span (when there are
// any). Static and iterated members then share it via MEMBER_OF(1).

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_members_and_iterator : !llvm.struct<"s3", (i32, array<4 x i32>, i32)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    %tag = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s3", (i32, array<4 x i32>, i32)>
    %b = llvm.getelementptr %arg[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s3", (i32, array<4 x i32>, i32)>
    %mtag = omp.map.info var_ptr(%tag : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    %mb = omp.map.info var_ptr(%b : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s3", (i32, array<4 x i32>, i32)>) map_clauses(storage) capture(ByRef) members(%mtag, %mb : [0], [2] : !llvm.ptr, !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %it = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %field = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s3", (i32, array<4 x i32>, i32)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c3 : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<4 x i32>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %mtag, %mb : !llvm.ptr, !llvm.ptr, !llvm.ptr) map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_members_and_iterator(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s3", (i32, array<4 x i32>, i32)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_members_and_iterator) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_members_and_iterator
// Pre-pass over the iterated elements ...
// CHECK: omp_mapper.iterspan.body:
// CHECK: omp.it.cont:
// ... then the partial parent's [begin, end) is widened to the union with the
// span (the selects fold since the trip count is constant) ...
// CHECK: %[[PBEGIN3:.*]] = select i1 true, i64 %{{.*}}, i64 %{{.*}}
// CHECK: %[[PEND3:.*]] = select i1 true, i64 %{{.*}}, i64 %{{.*}}
// CHECK: %[[PPTR3:.*]] = inttoptr i64 %[[PBEGIN3]] to ptr
// CHECK: %[[PSIZE3:.*]] = sub i64 %[[PEND3]], %[[PBEGIN3]]
// CHECK: %[[NUM3:.*]] = call i64 @__tgt_mapper_num_components(ptr %{{.*}})
// CHECK: %[[SHIFTED3:.*]] = shl i64 %[[NUM3]], 48
// ... and pushed unconditionally as the single parent (base = struct) ...
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %omp.arraymap.ptrcurrent, ptr %[[PPTR3]], i64 %[[PSIZE3]], i64 %{{.*}}, ptr @{{.*}})
// ... followed by the static members with MEMBER_OF(1) = 1 << 48 | TOFROM ...
// CHECK: add nuw i64 281474976710659, %[[SHIFTED3]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[TAG:.*]], ptr %[[TAG]], i64 4, i64 %{{.*}}, ptr @{{.*}})
// CHECK: add nuw i64 281474976710659, %[[SHIFTED3]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 4, i64 %{{.*}}, ptr @{{.*}})
// ... and the iterated elements, also MEMBER_OF(1).
// CHECK: omp_mapper.iterator.body:
// CHECK: add nuw i64 281474976710659, %[[SHIFTED3]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i64 %{{.*}}, ptr null)

// -----

// Elements of an ALLOCATABLE component, i.e. of pointee storage reached through
// a descriptor. The iterated entry is a ref_ptee map carrying the descriptor in
// var_ptr and its base address in var_ptr_ptr (the shape of a ref_ptee
// descriptor map); the descriptor itself is a static member with that same
// var_ptr. The elements live outside the variable, so they get a
// storage-only parent of their own spanning them, whose index is only known
// at runtime, and an ATTACH entry pointing the device descriptor at them. The
// descriptor, the parent and the ATTACH entry are pushed only when the
// iterator has elements.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_allocatable_iterator : !llvm.struct<"s_alloc", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_alloc", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %mdesc = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_alloc", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(storage) capture(ByRef) members(%mdesc : [1] : !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %n = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_alloc", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %nval = llvm.load %n : !llvm.ptr -> i32
    %ub = llvm.sext %nval : i32 to i64
    %it = omp.iterator(%iv: i64) = (%c0 to %ub step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%ub : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %mdesc : !llvm.ptr, !llvm.ptr) map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_allocatable_iterator(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_alloc", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_allocatable_iterator) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_allocatable_iterator
// CHECK-NEXT: entry:
// CHECK-NEXT: %omp.iterparent.begin = alloca i64
// CHECK-NEXT: %omp.iterparent.end = alloca i64
// CHECK-NEXT: %omp.iterparent.base = alloca ptr
//
// Pre-pass: the element address is the descriptor's base address plus the
// bounds' byte offset; the (loop-invariant) base address field is kept.
// CHECK: %[[DESC:.*]] = getelementptr i8, ptr %omp.arraymap.ptrcurrent, i64 8
// CHECK: %[[HAS_TRIPS:.*]] = icmp ne i64 %{{.*}}, 0
// CHECK: omp_mapper.iterspan.body:
// CHECK: %[[BADDR:.*]] = getelementptr i8, ptr %[[DESC]], i64 0
// CHECK: %[[DATA:.*]] = load ptr, ptr %[[BADDR]], align 8
// CHECK: %[[OFF:.*]] = mul i64 %{{.*}}, 4
// CHECK: getelementptr inbounds i8, ptr %[[DATA]], i64 %{{.*}}
// CHECK: call i64 @llvm.umin.i64
// CHECK: call i64 @llvm.umax.i64
// CHECK: store ptr %[[BADDR]], ptr %omp.iterparent.base
//
// The descriptor is a static component (its 48 bytes, always copied), pushed
// only when the iterator has elements ...
// CHECK: omp.it.cont:
// CHECK: %[[PBASE:.*]] = load ptr, ptr %omp.iterparent.base
// CHECK: %[[PBEGIN:.*]] = inttoptr i64 %[[PB:.*]] to ptr
// CHECK: %[[PSIZE:.*]] = sub i64 %{{.*}}, %[[PB]]
// CHECK: br i1 %[[HAS_TRIPS]], label %omp.component.push, label %omp.component.cont
// CHECK: omp.component.push:
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[DESC]], ptr %[[DESC]], i64 48, i64 %{{.*}}, ptr @{{.*}})
// CHECK: omp.component.cont:
//
// ... then the elements' parent: its index is the component count right
// before the push, giving the elements MEMBER_OF(count + 1).
// CHECK: %[[NUM:.*]] = call i64 @__tgt_mapper_num_components(ptr %{{.*}})
// CHECK: %[[IDX:.*]] = add i64 %[[NUM]], 1
// CHECK: %[[MEMBER_OF:.*]] = shl i64 %[[IDX]], 48
// CHECK: br i1 %[[HAS_TRIPS]], label %omp.pteeparent.push, label %omp.pteeparent.cont
// CHECK: omp.pteeparent.push:
// CHECK: %[[PTYPE:.*]] = phi i64 [ 0, %{{.*}} ], [ 0, %{{.*}} ], [ 0, %{{.*}} ], [ 0, %{{.*}} ]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[PBASE]], ptr %[[PBEGIN]], i64 %[[PSIZE]], i64 %{{.*}}, ptr null)
// CHECK: omp.pteeparent.cont:
//
// The elements, TOFROM (3) with the runtime MEMBER_OF ...
// CHECK: omp_mapper.iterator.body:
// CHECK: add nuw i64 3, %[[MEMBER_OF]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i64 %{{.*}}, ptr null)
//
// ... and the ATTACH (0x4000) of the descriptor to the elements' span; the
// outer map's modifiers are not applied to it.
// CHECK: br i1 %[[HAS_TRIPS]], label %omp.attach.push, label %omp.attach.cont
// CHECK: omp.attach.push:
// CHECK: %[[ATTACH_TYPE:.*]] = phi i64 [ 16384, %{{.*}} ], [ 16384, %{{.*}} ], [ 16384, %{{.*}} ], [ 16384, %{{.*}} ]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[PBASE]], ptr %[[PBEGIN]], i64 48, i64 %[[ATTACH_TYPE]], ptr null)
// CHECK: omp.attach.cont:

// -----

// Like the combined entry of a structure, the parent of the iterated elements
// is checked for presence, and uses the hold reference count, when they are.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_modifiers_pointee : !llvm.struct<"s_ptee", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_ptee", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %mdesc = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_ptee", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(storage) capture(ByRef) members(%mdesc : [0] : !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %it = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c4 : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(present, ompx_hold, to, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %mdesc : !llvm.ptr, !llvm.ptr) map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_enter_data_modifiers_pointee(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_ptee", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(to) capture(ByRef) mapper(@mapper_modifiers_pointee) name("") -> !llvm.ptr
    omp.target_enter_data map_entries(%map : !llvm.ptr)
    llvm.return
  }
}

// PRESENT (0x1000) and OMPX_HOLD (0x2000) on the parent of the elements.
// CHECK-LABEL: define internal void @.omp_mapper.mapper_modifiers_pointee
// CHECK: omp.pteeparent.push:
// CHECK: %[[PTYPE:.*]] = phi i64 [ 12288, %{{.*}} ], [ 12288, %{{.*}} ], [ 12288, %{{.*}} ], [ 12288, %{{.*}} ]
// CHECK: %[[PTYPE_MODS:.*]] = or i64 %[[PTYPE]], %{{.*}}
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i64 %[[PTYPE_MODS]], ptr null)
// CHECK: omp.pteeparent.cont:

// -----

// When the mapper maps the variable whole, the descriptor is part of that map
// and is pushed whether or not the iterator has elements.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_whole_pointee : !llvm.struct<"s_whole", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_whole", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %mdesc = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %whole = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_whole", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(tofrom) capture(ByRef) members(%mdesc : [1] : !llvm.ptr) name("") -> !llvm.ptr
    %it = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c4 : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%whole, %mdesc : !llvm.ptr, !llvm.ptr) map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_whole_pointee(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_whole", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_whole_pointee) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_whole_pointee
// CHECK-NOT: omp.component.push
// CHECK: omp.pteeparent.push:
// CHECK-NOT: omp.component.push
// CHECK: omp.attach.push:
// CHECK-NOT: omp.component.push
// CHECK: omp.arraymap.exit:

// -----

// Another static member maps the same descriptor, as the descriptor map of an
// ordinary locator of the same array does once both share the descriptor
// value, so the descriptor is pushed whether or not the iterator has elements.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_shared_pointee : !llvm.struct<"s_shared", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_shared", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %mord = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("v%a") -> !llvm.ptr
    %mdesc = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_shared", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(storage) capture(ByRef) members(%mord, %mdesc : [1], [1] : !llvm.ptr, !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %it = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c4 : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %mord, %mdesc : !llvm.ptr, !llvm.ptr, !llvm.ptr) map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_shared_pointee(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_shared", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_shared_pointee) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_shared_pointee
// CHECK-NOT: omp.component.push
// CHECK: omp.pteeparent.push:
// CHECK-NOT: omp.component.push
// CHECK: omp.attach.push:
// CHECK-NOT: omp.component.push
// CHECK: omp.arraymap.exit:

// -----

// Elements with a mapper of their own: the child mapper maps the element's
// members as entries of their own inside the parent, so the element it is
// given carries no MEMBER_OF.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @inner_pointee : !llvm.struct<"e_ptee", (i32, i32)> {
  ^bb0(%arg: !llvm.ptr):
    %x = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"e_ptee", (i32, i32)>
    %mx = omp.map.info var_ptr(%x : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) name("") -> !llvm.ptr
    omp.declare_mapper.info map_entries(%mx : !llvm.ptr)
  }

  omp.declare_mapper @mapper_child_pointee : !llvm.struct<"s_child", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c3 = llvm.mlir.constant(3 : i64) : i64
    %c8 = llvm.mlir.constant(8 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_child", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>
    %mdesc = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_child", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(storage) capture(ByRef) members(%mdesc : [0] : !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %it = omp.iterator(%iv: i64) = (%c0 to %c3 step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c3 : i64) stride(%c8 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, !llvm.struct<"e_ptee", (i32, i32)>) bounds(%bounds) mapper(@inner_pointee) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %mdesc : !llvm.ptr, !llvm.ptr) map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_child_pointee(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_child", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_child_pointee) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_child_pointee
// CHECK: omp.pteeparent.push:
// CHECK: omp_mapper.iterator.body:
// CHECK-NOT: add nuw i64 3,
// CHECK: %[[CTYPE:.*]] = phi i64 [ 0, %{{.*}} ], [ 1, %{{.*}} ], [ 2, %{{.*}} ], [ 3, %{{.*}} ]
// CHECK: %[[CTYPE_MODS:.*]] = or i64 %[[CTYPE]], %{{.*}}
// CHECK: call void @.omp_mapper.inner_pointee(ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i64 %[[CTYPE_MODS]], ptr null)

// -----

// Elements of two ALLOCATABLE components and no other member: the variable's
// partial parent groups only the two descriptors, so it is pushed only when
// one of them is, and an empty iterator maps nothing of the variable.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_two_pointees : !llvm.struct<"s_two", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, i32)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %desca = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_two", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, i32)>
    %descb = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_two", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, i32)>
    %ma = omp.map.info var_ptr(%desca : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %mb = omp.map.info var_ptr(%descb : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_two", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, i32)>) map_clauses(storage) capture(ByRef) members(%ma, %mb : [0], [1] : !llvm.ptr, !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %n = llvm.getelementptr %arg[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_two", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, i32)>
    %nval = llvm.load %n : !llvm.ptr -> i32
    %ub = llvm.sext %nval : i32 to i64
    %ita = omp.iterator(%iv: i64) = (%c0 to %ub step %c1) {
      %baddr = llvm.getelementptr %desca[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%ub : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desca : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    %itb = omp.iterator(%iv: i64) = (%c0 to %ub step %c1) {
      %baddr = llvm.getelementptr %descb[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%ub : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%descb : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %ma, %mb : !llvm.ptr, !llvm.ptr, !llvm.ptr) map_iterated(%ita, %itb : !omp.iterated<!llvm.ptr>, !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_two_pointees(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_two", (struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, i32)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_two_pointees) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_two_pointees
// CHECK: %[[HAS_TRIPS_A:.*]] = icmp ne i64 %{{.*}}, 0
// CHECK: %[[HAS_TRIPS_B:.*]] = icmp ne i64 %{{.*}}, 0
// CHECK: %[[ANY_A:.*]] = or i1 {{.*}}%[[HAS_TRIPS_A]]
// CHECK: %[[ANY:.*]] = or i1 %[[ANY_A]], %[[HAS_TRIPS_B]]
// CHECK: br i1 %[[ANY]], label %omp.iterparent.push, label %omp.iterparent.cont
// CHECK: omp.iterparent.push:
// CHECK: call void @__tgt_push_mapper_component(
// CHECK: omp.iterparent.cont:
//
// The descriptors' MEMBER_OF counts the parent whether or not it was pushed.
// CHECK: %[[NUM:.*]] = call i64 @__tgt_mapper_num_components(ptr %{{.*}})
// CHECK: sub i64 %[[NUM]], 1
// CHECK: br i1 %[[HAS_TRIPS_A]], label %omp.component.push, label %omp.component.cont
// CHECK: br i1 %[[HAS_TRIPS_B]], label %omp.component.push{{.*}}, label %omp.component.cont

// -----

// Elements of an ALLOCATABLE component and of a plain array component, with no
// other member mapped. The descriptor and the plain array's elements are both
// parts of the variable, so the variable's partial parent groups them and
// spans both. It is pushed when either of them is.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_pointee_and_plain : !llvm.struct<"s_mixed", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<6 x i32>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c4 = llvm.mlir.constant(4 : i64) : i64
    %c5 = llvm.mlir.constant(5 : i64) : i64
    %desc = llvm.getelementptr %arg[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_mixed", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<6 x i32>)>
    %mdesc = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(always, to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_mixed", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<6 x i32>)>) map_clauses(storage) capture(ByRef) members(%mdesc : [1] : !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %n = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_mixed", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<6 x i32>)>
    %nval = llvm.load %n : !llvm.ptr -> i32
    %ub = llvm.sext %nval : i32 to i64
    %itf = omp.iterator(%iv: i64) = (%c0 to %ub step %c1) {
      %field = llvm.getelementptr %arg[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_mixed", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<6 x i32>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c5 : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<6 x i32>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    %ita = omp.iterator(%iv: i64) = (%c0 to %ub step %c1) {
      %baddr = llvm.getelementptr %desc[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%ub : i64) stride(%c4 : i64) start_idx(%c0 : i64) stride_in_bytes(true)
      %m = omp.map.info var_ptr(%desc : !llvm.ptr, !llvm.struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>) map_clauses(tofrom, ref_ptee) capture(ByRef) var_ptr_ptr(%baddr : !llvm.ptr, i32) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %mdesc : !llvm.ptr, !llvm.ptr) map_iterated(%itf, %ita : !omp.iterated<!llvm.ptr>, !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_pointee_and_plain(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_mixed", (i32, struct<(ptr, i64, i32, i8, i8, i8, i8, array<1 x array<3 x i64>>)>, array<6 x i32>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_pointee_and_plain) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_pointee_and_plain
// CHECK: %[[HAS_TRIPS_F:.*]] = icmp ne i64 %{{.*}}, 0
// CHECK: %[[ANY:.*]] = or i1 {{.*}}%[[HAS_TRIPS_F]]
// CHECK: %[[HAS_TRIPS_A:.*]] = icmp ne i64 %{{.*}}, 0
//
// The parent, storage only (map type 0), spans the descriptor and, when there
// are any, the plain array's elements.
// CHECK: %[[PCOND:.*]] = or i1 %[[ANY]], %[[HAS_TRIPS_A]]
// CHECK: %[[DBEGIN:.*]] = ptrtoint ptr %[[DESC:.*]] to i64
// CHECK: %[[DMIN:.*]] = call i64 @llvm.umin.i64(i64 %[[DBEGIN]], i64 %{{.*}})
// CHECK: %omp.iterparent.begin.merged = select i1 %[[ANY]], i64 %[[DMIN]], i64 %[[DBEGIN]]
// CHECK: %omp.iterparent.end.merged = select i1 %[[ANY]], i64 %{{.*}}, i64 %{{.*}}
// CHECK: %[[PPTR:.*]] = inttoptr i64 %omp.iterparent.begin.merged to ptr
// CHECK: %[[PSIZE:.*]] = sub i64 %omp.iterparent.end.merged, %omp.iterparent.begin.merged
// CHECK: br i1 %[[PCOND]], label %omp.iterparent.push, label %omp.iterparent.cont
// CHECK: omp.iterparent.push:
// CHECK: %omp.maptype = phi i64 [ 0, %omp.type.alloc ], [ 0, %omp.type.to ], [ 0, %omp.type.from ], [ 0, %omp.type.to.else ]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %omp.arraymap.ptrcurrent, ptr %[[PPTR]], i64 %[[PSIZE]], i64 %{{.*}}, ptr @{{.*}})
// CHECK: omp.iterparent.cont:
// CHECK: %[[NUM:.*]] = call i64 @__tgt_mapper_num_components(ptr %{{.*}})
// CHECK: %[[BASE:.*]] = sub i64 %[[NUM]], 1
// CHECK: %[[SHIFTED:.*]] = shl i64 %[[BASE]], 48
//
// The descriptor, MEMBER_OF(1) | ALWAYS | TO, is pushed only with the
// ALLOCATABLE's elements.
// CHECK: br i1 %[[HAS_TRIPS_A]], label %omp.component.push, label %omp.component.cont
// CHECK: omp.component.push:
// CHECK: add nuw i64 281474976710661, %[[SHIFTED]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[DESC]], ptr %[[DESC]], i64 48, i64 %{{.*}}, ptr @{{.*}})
//
// The plain array's elements, MEMBER_OF(1) | TOFROM.
// CHECK: omp_mapper.iterator.body:
// CHECK: add nuw i64 281474976710659, %[[SHIFTED]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i64 %{{.*}}, ptr null)

// -----

// One member mapped statically and elements of a plain array component: the
// member alone would be mapped as an individual entry, so the variable's
// partial parent is kept for the elements and spans the member too. It is
// pushed unconditionally, as the member always is.

module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  omp.declare_mapper @mapper_member_and_plain : !llvm.struct<"s_one", (i32, array<4 x i32>, array<6 x i32>)> {
  ^bb0(%arg: !llvm.ptr):
    %c0 = llvm.mlir.constant(0 : i64) : i64
    %c1 = llvm.mlir.constant(1 : i64) : i64
    %c2 = llvm.mlir.constant(2 : i64) : i64
    %c5 = llvm.mlir.constant(5 : i64) : i64
    %n = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_one", (i32, array<4 x i32>, array<6 x i32>)>
    %mn = omp.map.info var_ptr(%n : !llvm.ptr, i32) map_clauses(to) capture(ByRef) name("") -> !llvm.ptr
    %parent = omp.map.info var_ptr(%arg : !llvm.ptr, !llvm.struct<"s_one", (i32, array<4 x i32>, array<6 x i32>)>) map_clauses(storage) capture(ByRef) members(%mn : [0] : !llvm.ptr) name("") partial_map(true) -> !llvm.ptr
    %it = omp.iterator(%iv: i64) = (%c0 to %c2 step %c1) {
      %field = llvm.getelementptr %arg[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"s_one", (i32, array<4 x i32>, array<6 x i32>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) extent(%c5 : i64) stride(%c1 : i64) start_idx(%c0 : i64)
      %m = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<6 x i32>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) name("") -> !llvm.ptr
      omp.yield(%m : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_entries(%parent, %mn : !llvm.ptr, !llvm.ptr) map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @target_data_member_and_plain(%addr : !llvm.ptr) {
    %map = omp.map.info var_ptr(%addr : !llvm.ptr, !llvm.struct<"s_one", (i32, array<4 x i32>, array<6 x i32>)>) map_clauses(tofrom) capture(ByRef) mapper(@mapper_member_and_plain) name("") -> !llvm.ptr
    omp.target_data map_entries(%map : !llvm.ptr) {}
    llvm.return
  }
}

// CHECK-LABEL: define internal void @.omp_mapper.mapper_member_and_plain
// The parent, storage only (map type 0), spans the member and the elements.
// CHECK-NOT: omp.iterparent.push
// CHECK: omp.it.cont:
// CHECK: %[[NBEGIN:.*]] = ptrtoint ptr %[[N:.*]] to i64
// CHECK: %[[NMIN:.*]] = call i64 @llvm.umin.i64(i64 %[[NBEGIN]], i64 %{{.*}})
// CHECK: %omp.iterparent.begin.merged = select i1 true, i64 %[[NMIN]], i64 %[[NBEGIN]]
// CHECK: %[[PPTR2:.*]] = inttoptr i64 %omp.iterparent.begin.merged to ptr
// CHECK: %[[PSIZE2:.*]] = sub i64 %omp.iterparent.end.merged, %omp.iterparent.begin.merged
// CHECK: %[[NUM2:.*]] = call i64 @__tgt_mapper_num_components(ptr %{{.*}})
// CHECK: %[[SHIFTED2:.*]] = shl i64 %[[NUM2]], 48
// CHECK-NOT: omp.iterparent.push
// CHECK: %omp.maptype = phi i64 [ 0, %omp.type.alloc ], [ 0, %omp.type.to ], [ 0, %omp.type.from ], [ 0, %omp.type.to.else ]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %omp.arraymap.ptrcurrent, ptr %[[PPTR2]], i64 %[[PSIZE2]], i64 %{{.*}}, ptr @{{.*}})
//
// The member, MEMBER_OF(1) | TO, and the elements, MEMBER_OF(1) | TOFROM.
// CHECK: add nuw i64 281474976710657, %[[SHIFTED2]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %[[N]], ptr %[[N]], i64 4, i64 %{{.*}}, ptr @{{.*}})
// CHECK: omp_mapper.iterator.body:
// CHECK: add nuw i64 281474976710659, %[[SHIFTED2]]
// CHECK: call void @__tgt_push_mapper_component(ptr %{{.*}}, ptr %{{.*}}, ptr %{{.*}}, i64 %{{.*}}, i64 %{{.*}}, ptr null)
