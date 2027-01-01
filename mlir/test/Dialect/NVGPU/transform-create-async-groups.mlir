// RUN: mlir-opt %s -transform-interpreter -split-input-file --verify-diagnostics | FileCheck %s

// Check that we produce async copies from the vector.transfer_xxx operations.
builtin.module {
  // CHECK-LABEL: @copies_to_asyncs
  func.func @copies_to_asyncs(%a: memref<1024x1024xf32>) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // Make sure we emit the bypassL1.
    // CHECK: %[[CP0:.*]] = nvgpu.device_async_copy {{.*}}, {{.*}}, 4 bypassL1 :
    %1 = vector.transfer_read %a[%c0, %c0], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    // CHECK-NOT: nvgpu.device_async_create_group

    // CHECK: %[[CP1:.*]] = nvgpu.device_async_copy {{.*}}, {{.*}}, 1
    %2 = vector.transfer_read %a[%c0, %c4], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<1xf32>
    vector.transfer_write %2, %0[%c0, %c4, %c0] {in_bounds = [true]} : vector<1xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    // CHECK: %[[G:.*]] = nvgpu.device_async_create_group %[[CP0]], %[[CP1]]
    // CHECK: nvgpu.device_async_wait %[[G]]
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func bypass_l1 : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// Check that we properly take `bypass_l1 = false` into account.
// I.e., we shouldn't be generating bypassL1 attributes.
builtin.module {
  // CHECK-LABEL: @copies_to_asyncs_no_mma
  func.func @copies_to_asyncs_no_mma(%a: memref<1024x1024xf32>) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // Make sure we don't emit the bypassL1.
    // CHECK: %[[CP0:.*]] = nvgpu.device_async_copy {{.*}}, {{.*}}, 4 :
    %1 = vector.transfer_read %a[%c0, %c0], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    // CHECK-NOT: nvgpu.device_async_create_group

    // CHECK: %[[CP1:.*]] = nvgpu.device_async_copy {{.*}}, {{.*}}, 1 :
    %2 = vector.transfer_read %a[%c0, %c4], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<1xf32>
    vector.transfer_write %2, %0[%c0, %c4, %c0] {in_bounds = [true]} : vector<1xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    // CHECK: %[[G:.*]] = nvgpu.device_async_create_group %[[CP0]], %[[CP1]]
    // CHECK: nvgpu.device_async_wait %[[G]]
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// Check that pattern works with vector.load/vector.store.
builtin.module {
  // CHECK-LABEL: @copies_to_asyncs_load_store
  func.func @copies_to_asyncs_load_store(%a: memref<1024x1024xf32>) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[CP0:.*]] = nvgpu.device_async_copy {{.*}}, {{.*}}, 4 :
    %1 = vector.load %a[%c0, %c0] : memref<1024x1024xf32>, vector<4xf32>
    vector.store %1, %0[%c0, %c0, %c0] : memref<4x32x16xf32, #gpu.address_space<workgroup>>, vector<4xf32>
    // CHECK-NOT: nvgpu.device_async_create_group

    // CHECK: %[[CP1:.*]] = nvgpu.device_async_copy {{.*}}, {{.*}}, 1 :
    %2 = vector.load %a[%c0, %c4] : memref<1024x1024xf32>, vector<1xf32>
    vector.store %2, %0[%c0, %c4, %c0] : memref<4x32x16xf32, #gpu.address_space<workgroup>>, vector<1xf32>
    // CHECK: %[[G:.*]] = nvgpu.device_async_create_group %[[CP0]], %[[CP1]]
    // CHECK: nvgpu.device_async_wait %[[G]]
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// Check that pattern skips unaligned and unsupported sizes.
builtin.module {
  // CHECK-LABEL: @copies_to_asyncs_load_store
  func.func @copies_to_asyncs_load_store(%a: memref<1024x1024xf32>, %b: memref<1024x1024xf16>) {
    %alloc = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %alloc_1 = memref.alloc() : memref<4x32x16xf16, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %cst_0 = arith.constant 0.000000e+00 : f32

    // Requires 1-D vector load
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.load
    //     CHECK: vector.store
    %1 = vector.load %a[%c0, %c4] : memref<1024x1024xf32>, vector<2x2xf32>
    vector.store %1, %alloc[%c0, %c4, %c0] : memref<4x32x16xf32, #gpu.address_space<workgroup>>, vector<2x2xf32>
    // CHECK-NOT: nvgpu.device_async_create_group

    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.load
    //     CHECK: vector.store
    %2 = vector.load %b[%c0, %c4] : memref<1024x1024xf16>, vector<1xf16>
    vector.store %2, %alloc_1[%c0, %c4, %c0] : memref<4x32x16xf16, #gpu.address_space<workgroup>>, vector<1xf16>
    // CHECK-NOT: nvgpu.device_async_create_group
    return
  }

  // The copy size is computed from the bit width of the element type, which
  // is its storage size for 128-bit elements but not for i1 or f4E2M1FN
  // elements; index has no bit width.
  // CHECK-LABEL: @read_i128(
  func.func @read_i128(%a: memref<1024x1024xi128>) {
    %0 = memref.alloc() : memref<4x32x1xi128, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0 : i128
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 1 :
    %1 = vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true]} : memref<1024x1024xi128>, vector<1xi128>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<1xi128>, memref<4x32x1xi128, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @negative_read_i1(
  func.func @negative_read_i1(%a: memref<1024x1024xi1>) {
    %0 = memref.alloc() : memref<4x32x32xi1, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant false
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %1 = vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true]} : memref<1024x1024xi1>, vector<32xi1>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<32xi1>, memref<4x32x32xi1, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @negative_read_index(
  func.func @negative_read_index(%a: memref<1024x1024xindex>) {
    %0 = memref.alloc() : memref<4x32x16xindex, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %1 = vector.transfer_read %a[%c0, %c0], %c0 {in_bounds = [true]} : memref<1024x1024xindex>, vector<4xindex>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xindex>, memref<4x32x16xindex, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @negative_read_f4(
  func.func @negative_read_f4(%a: memref<1024x1024xf4E2M1FN>) {
    %0 = memref.alloc() : memref<4x32x8xf4E2M1FN, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f4E2M1FN
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %1 = vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true]} : memref<1024x1024xf4E2M1FN>, vector<8xf4E2M1FN>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<8xf4E2M1FN>, memref<4x32x8xf4E2M1FN, #gpu.address_space<workgroup>>
    return
  }

  // The copy size is computed from the memref element type, which must be the
  // vector element type.
  // CHECK-LABEL: @negative_load_memref_of_vectors(
  func.func @negative_load_memref_of_vectors(%a: memref<1024xvector<4xf32>>) {
    %0 = memref.alloc() : memref<128xvector<4xf32>, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.store
    %1 = vector.load %a[%c0] : memref<1024xvector<4xf32>>, vector<4xf32>
    vector.store %1, %0[%c0] : memref<128xvector<4xf32>, #gpu.address_space<workgroup>>, vector<4xf32>
    return
  }

  // The copy size of a scalable vector is not known at compile time.
  // CHECK-LABEL: @negative_read_scalable(
  func.func @negative_read_scalable(%a: memref<1024x1024xi32>) {
    %0 = memref.alloc() : memref<4x32x128xi32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0 : i32
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %1 = vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true]} : memref<1024x1024xi32>, vector<[4]xi32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<[4]xi32>, memref<4x32x128xi32, #gpu.address_space<workgroup>>
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// vector.transfer_read with a mask.
builtin.module {
  // CHECK-LABEL: @read_with_mask(
  // CHECK-SAME: %{{.*}}: memref<1024x1024xf32>, %[[sz:.*]]: index
  func.func @read_with_mask(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[max:.*]] = arith.maxsi %[[sz]], %{{.*}} : index
    // CHECK: %[[n:.*]] = arith.minsi %[[max]], %{{.*}} : index
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[n]] bypassL1 :
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %cst_0, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>

    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func bypass_l1 : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// vector.transfer_read masked by vector.mask: same as with the mask operand.
builtin.module {
  // CHECK-LABEL: @read_masked_by_vector_mask(
  // CHECK-SAME: %{{.*}}: memref<1024x1024xf32>, %[[sz:.*]]: index
  func.func @read_masked_by_vector_mask(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[max:.*]] = arith.maxsi %[[sz]], %{{.*}} : index
    // CHECK: %[[n:.*]] = arith.minsi %[[max]], %{{.*}} : index
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[n]] bypassL1 :
    // CHECK-NOT: vector.transfer_write
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.mask %mask { vector.transfer_read %a[%c0, %c0], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32> } : vector<4xi1> -> vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // A read masked by vector.mask between two copies does not split the group.
  // CHECK-LABEL: @reads_masked_by_vector_mask_one_group(
  func.func @reads_masked_by_vector_mask_one_group(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[cp0:.*]] = nvgpu.device_async_copy
    // CHECK: %[[cp1:.*]] = nvgpu.device_async_copy
    // CHECK: %[[g:.*]] = nvgpu.device_async_create_group %[[cp0]], %[[cp1]]
    // CHECK: nvgpu.device_async_wait %[[g]]
    // CHECK-NOT: nvgpu.device_async_create_group
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.mask %mask { vector.transfer_read %a[%c0, %c0], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32> } : vector<4xi1> -> vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %2 = vector.mask %mask { vector.transfer_read %a[%c0, %c4], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32> } : vector<4xi1> -> vector<4xf32>
    vector.transfer_write %2, %0[%c0, %c0, %c4] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // The async copy zero-fills the elements that it does not read, so a
  // vector.mask with a passthru is not supported.
  // CHECK-LABEL: @negative_read_masked_by_vector_mask_passthru(
  func.func @negative_read_masked_by_vector_mask_passthru(%a: memref<1024x1024xf32>, %sz: index, %passthru: vector<4xf32>) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.mask
    //     CHECK: vector.transfer_write
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.mask %mask, %passthru { vector.transfer_read %a[%c0, %c0], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32> } : vector<4xi1> -> vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // The padding check applies to the mask of vector.mask too.
  // CHECK-LABEL: @negative_read_masked_by_vector_mask_nonzero_padding(
  func.func @negative_read_masked_by_vector_mask_nonzero_padding(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 1.0 : f32
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.mask
    //     CHECK: vector.transfer_write
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.mask %mask { vector.transfer_read %a[%c0, %c0], %pad {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32> } : vector<4xi1> -> vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func bypass_l1 : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// vector.create_mask clamps its size to [0, 4]: the number of elements read
// must be clamped the same way.
builtin.module {
  // CHECK-LABEL: @read_with_mask_larger_than_vector(
  func.func @read_with_mask_larger_than_vector(%a: memref<1024x1024xf32>, %i: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %sz = arith.constant 8 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[n:.*]] = arith.constant 4 : index
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[n]] :
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%i, %i], %cst_0, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%i, %i, %i] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @read_with_mask_negative_size(
  func.func @read_with_mask_negative_size(%a: memref<1024x1024xf32>, %i: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %sz = arith.constant -1 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[n:.*]] = arith.constant 0 : index
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[n]] :
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%i, %i], %cst_0, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%i, %i, %i] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// Same for a mask extracted from a 2D vector.create_mask: the size of the
// last dimension is clamped to [0, 4].
builtin.module {
  // CHECK-LABEL: @read_2d_with_mask_larger_than_vector(
  func.func @read_2d_with_mask_larger_than_vector(%sz0: index, %a: memref<1024x1024xf32>, %i: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %sz1 = arith.constant 8 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[n:.*]] = arith.constant 4 : index
    // CHECK: %[[s0:.*]] = arith.select %{{.*}}, %[[n]], %{{.*}}
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[s0]] bypassL1
    // CHECK: %[[s1:.*]] = arith.select %{{.*}}, %[[n]], %{{.*}}
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[s1]] bypassL1
    %mask = vector.create_mask %sz0, %sz1 : vector<2x4xi1>
    %1 = vector.transfer_read %a[%i, %i], %cst_0, %mask {in_bounds = [true, true]} : memref<1024x1024xf32>, vector<2x4xf32>
    vector.transfer_write %1, %0[%i, %i, %i] {in_bounds = [true, true]} : vector<2x4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @read_2d_with_mask_negative_size(
  func.func @read_2d_with_mask_negative_size(%sz0: index, %a: memref<1024x1024xf32>, %i: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %sz1 = arith.constant -1 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[n:.*]] = arith.constant 0 : index
    // CHECK: %[[s0:.*]] = arith.select %{{.*}}, %[[n]], %{{.*}}
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[s0]] bypassL1
    // CHECK: %[[s1:.*]] = arith.select %{{.*}}, %[[n]], %{{.*}}
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[s1]] bypassL1
    %mask = vector.create_mask %sz0, %sz1 : vector<2x4xi1>
    %1 = vector.transfer_read %a[%i, %i], %cst_0, %mask {in_bounds = [true, true]} : memref<1024x1024xf32>, vector<2x4xf32>
    vector.transfer_write %1, %0[%i, %i, %i] {in_bounds = [true, true]} : vector<2x4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.apply_patterns to %top_level_func {
        transform.apply_patterns.vector.transfer_to_scf max_transfer_rank = 1 full_unroll = true
      } : !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func bypass_l1 : (!transform.any_op) -> (!transform.any_op)
      %top_level_func_2 = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.apply_cse to %top_level_func_2 : !transform.any_op
      transform.yield
    }
  }
}

// -----

// A mask extracted from a vector.create_mask at dynamic and mixed positions.
builtin.module {
  // CHECK-LABEL: @read_with_mask_dynamic_extract_position(
  //  CHECK-SAME:     %[[sz0:.*]]: index, %[[sz1:.*]]: index, %{{.*}}: memref<1024x1024xf32>, %{{.*}}: index, %[[pos:.*]]: index
  func.func @read_with_mask_dynamic_extract_position(%sz0: index, %sz1: index, %a: memref<1024x1024xf32>, %i: index, %pos: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[cmp:.*]] = arith.cmpi slt, %[[pos]], %[[sz0]] : index
    // CHECK-DAG: %[[c0:.*]] = arith.constant 0 : index
    // CHECK-DAG: %[[c4:.*]] = arith.constant 4 : index
    // CHECK: %[[max:.*]] = arith.maxsi %[[sz1]], %[[c0]] : index
    // CHECK: %[[n:.*]] = arith.minsi %[[max]], %[[c4]] : index
    // CHECK: %[[s:.*]] = arith.select %[[cmp]], %[[n]], %[[c0]] : index
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[s]] :
    // CHECK-NOT: vector.transfer_write
    %mask_2d = vector.create_mask %sz0, %sz1 : vector<2x4xi1>
    %mask = vector.extract %mask_2d[%pos] : vector<4xi1> from vector<2x4xi1>
    %1 = vector.transfer_read %a[%i, %i], %cst_0, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%i, %i, %i] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @read_with_mask_mixed_extract_position(
  //  CHECK-SAME:     %[[sz0:.*]]: index, %[[sz1:.*]]: index, %[[sz2:.*]]: index, %{{.*}}: memref<1024x1024xf32>, %{{.*}}: index, %[[pos0:.*]]: index
  func.func @read_with_mask_mixed_extract_position(%sz0: index, %sz1: index, %sz2: index, %a: memref<1024x1024xf32>, %i: index, %pos0: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[cmp0:.*]] = arith.cmpi slt, %[[pos0]], %[[sz0]] : index
    // CHECK: %[[c1:.*]] = arith.constant 1 : index
    // CHECK: %[[cmp1:.*]] = arith.cmpi slt, %[[c1]], %[[sz1]] : index
    // CHECK: %[[cond:.*]] = arith.andi %[[cmp1]], %[[cmp0]] : i1
    // CHECK-DAG: %[[c0:.*]] = arith.constant 0 : index
    // CHECK-DAG: %[[c4:.*]] = arith.constant 4 : index
    // CHECK: %[[max:.*]] = arith.maxsi %[[sz2]], %[[c0]] : index
    // CHECK: %[[n:.*]] = arith.minsi %[[max]], %[[c4]] : index
    // CHECK: %[[s:.*]] = arith.select %[[cond]], %[[n]], %[[c0]] : index
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[s]] :
    // CHECK-NOT: vector.transfer_write
    %mask_3d = vector.create_mask %sz0, %sz1, %sz2 : vector<2x3x4xi1>
    %mask = vector.extract %mask_3d[%pos0, 1] : vector<4xi1> from vector<2x3x4xi1>
    %1 = vector.transfer_read %a[%i, %i], %cst_0, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%i, %i, %i] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @read_masked_by_vector_mask_dynamic_extract_position(
  //  CHECK-SAME:     %[[sz0:.*]]: index, %[[sz1:.*]]: index, %{{.*}}: memref<1024x1024xf32>, %{{.*}}: index, %[[pos:.*]]: index
  func.func @read_masked_by_vector_mask_dynamic_extract_position(%sz0: index, %sz1: index, %a: memref<1024x1024xf32>, %i: index, %pos: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK: %[[cmp:.*]] = arith.cmpi slt, %[[pos]], %[[sz0]] : index
    // CHECK-DAG: %[[c0:.*]] = arith.constant 0 : index
    // CHECK-DAG: %[[c4:.*]] = arith.constant 4 : index
    // CHECK: %[[max:.*]] = arith.maxsi %[[sz1]], %[[c0]] : index
    // CHECK: %[[n:.*]] = arith.minsi %[[max]], %[[c4]] : index
    // CHECK: %[[s:.*]] = arith.select %[[cmp]], %[[n]], %[[c0]] : index
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %[[s]] :
    // CHECK-NOT: vector.transfer_write
    %mask_2d = vector.create_mask %sz0, %sz1 : vector<2x4xi1>
    %mask = vector.extract %mask_2d[%pos] : vector<4xi1> from vector<2x4xi1>
    %1 = vector.mask %mask { vector.transfer_read %a[%i, %i], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32> } : vector<4xi1> -> vector<4xf32>
    vector.transfer_write %1, %0[%i, %i, %i] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func : (!transform.any_op) -> (!transform.any_op)
      %top_level_func_2 = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.apply_cse to %top_level_func_2 : !transform.any_op
      transform.yield
    }
  }
}

// -----

// vector.transfer_write masked by vector.mask: not converted.
builtin.module {
  // CHECK-LABEL: @negative_write_masked_by_vector_mask(
  func.func @negative_write_masked_by_vector_mask(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.mask
    //     CHECK:   vector.transfer_write
    %1 = vector.transfer_read %a[%c0, %c0], %cst_0 {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    %mask = vector.create_mask %sz : vector<4xi1>
    vector.mask %mask { vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>> } : vector<4xi1>
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// vector.transfer_read with a mask: the async copy zero-fills the elements it
// does not read, so only a zero or poison padding is supported.
builtin.module {
  // CHECK-LABEL: @read_with_mask_i32_zero_padding(
  func.func @read_with_mask_i32_zero_padding(%a: memref<1024x1024xi32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xi32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0 : i32
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %{{.*}} :
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %pad, %mask {in_bounds = [true]} : memref<1024x1024xi32>, vector<4xi32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xi32>, memref<4x32x16xi32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @read_with_mask_poison_padding(
  func.func @read_with_mask_poison_padding(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = ub.poison : f32
    // CHECK: nvgpu.device_async_copy {{.*}}, {{.*}}, 4, %{{.*}} :
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %pad, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @negative_read_with_mask_nonzero_padding(
  func.func @negative_read_with_mask_nonzero_padding(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 1.000000e+00 : f32
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %pad, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @negative_read_with_mask_negative_zero_padding(
  func.func @negative_read_with_mask_negative_zero_padding(%a: memref<1024x1024xf32>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant -0.000000e+00 : f32
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %pad, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // CHECK-LABEL: @negative_read_with_mask_dynamic_padding(
  func.func @negative_read_with_mask_dynamic_padding(%a: memref<1024x1024xf32>, %sz: index, %pad: f32) {
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %mask = vector.create_mask %sz : vector<4xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %pad, %mask {in_bounds = [true]} : memref<1024x1024xf32>, vector<4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>
    return
  }

  // A non-zero padding that does not fit in 64 bits (2^100).
  // CHECK-LABEL: @negative_read_with_mask_i128_wide_padding(
  func.func @negative_read_with_mask_i128_wide_padding(%a: memref<1024x1024xi128>, %sz: index) {
    %0 = memref.alloc() : memref<4x32x1xi128, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %pad = arith.constant 1267650600228229401496703205376 : i128
    // CHECK-NOT: nvgpu.device_async_copy
    //     CHECK: vector.transfer_write
    %mask = vector.create_mask %sz : vector<1xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %pad, %mask {in_bounds = [true]} : memref<1024x1024xi128>, vector<1xi128>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true]} : vector<1xi128>, memref<4x32x1xi128, #gpu.address_space<workgroup>>
    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func : (!transform.any_op) -> (!transform.any_op)
      transform.yield
    }
  }
}

// -----

// 2D vector.transfer_read with a mask.
builtin.module {
  // CHECK-LABEL: @read_2d_with_mask(
  //  CHECK-SAME:     %[[sz0:.*]]: index, %[[sz1:.*]]: index, %[[a:.*]]: memref<1024x1024xf32>
  func.func @read_2d_with_mask(%sz0: index, %sz1: index, %a: memref<1024x1024xf32>) {
    // CHECK-DAG: %[[c0:.*]] = arith.constant 0 : index
    // CHECK-DAG: %[[c1:.*]] = arith.constant 1 : index
    // CHECK-DAG: %[[c2:.*]] = arith.constant 2 : index
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f32

    // CHECK: %[[cmpi0:.*]] = arith.cmpi slt, %[[c0]], %[[sz0]]
    // CHECK: %[[c4:.*]] = arith.constant 4 : index
    // CHECK: %[[max:.*]] = arith.maxsi %[[sz1]], %[[c0]]
    // CHECK: %[[n:.*]] = arith.minsi %[[max]], %[[c4]]
    // CHECK: %[[s0:.*]] = arith.select %[[cmpi0]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c0]], %[[c0]]], {{.*}}, 4, %[[s0]] bypassL1

    // CHECK: %[[cmpi1:.*]] = arith.cmpi slt, %[[c1]], %[[sz0]]
    // CHECK: %[[s1:.*]] = arith.select %[[cmpi1]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c1]], %[[c0]]], {{.*}}, 4, %[[s1]] bypassL1

    // CHECK: %[[cmpi2:.*]] = arith.cmpi slt, %[[c2]], %[[sz0]]
    // CHECK: %[[s2:.*]] = arith.select %[[cmpi2]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c2]], %[[c0]]], {{.*}}, 4, %[[s2]] bypassL1
    %mask = vector.create_mask %sz0, %sz1 : vector<3x4xi1>
    %1 = vector.transfer_read %a[%c0, %c0], %cst_0, %mask {in_bounds = [true, true]} : memref<1024x1024xf32>, vector<3x4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true, true]} : vector<3x4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>

    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.apply_patterns to %top_level_func {
        transform.apply_patterns.vector.transfer_to_scf max_transfer_rank = 1 full_unroll = true
      } : !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func bypass_l1 : (!transform.any_op) -> (!transform.any_op)
      %top_level_func_2 = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.apply_cse to %top_level_func_2 : !transform.any_op
      transform.yield
    }
  }
}

// -----

// 3D vector.transfer_read with a mask.
builtin.module {
  // CHECK-LABEL: @read_3d_with_mask(
  //  CHECK-SAME:     %[[sz0:.*]]: index, %[[sz1:.*]]: index, %[[sz2:.*]]: index, %[[a:.*]]: memref<1024x1024x1024xf32>
  func.func @read_3d_with_mask(%sz0: index, %sz1: index, %sz2: index, %a: memref<1024x1024x1024xf32>) {
    // CHECK-DAG: %[[c0:.*]] = arith.constant 0 : index
    // CHECK-DAG: %[[c1:.*]] = arith.constant 1 : index
    // CHECK-DAG: %[[c2:.*]] = arith.constant 2 : index
    %0 = memref.alloc() : memref<4x32x16xf32, #gpu.address_space<workgroup>>
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f32

    // CHECK: %[[cmpi0:.*]] = arith.cmpi slt, %[[c0]], %[[sz0]]
    // CHECK: %[[cmpi1:.*]] = arith.cmpi slt, %[[c0]], %[[sz1]]
    // CHECK: %[[cond0:.*]] = arith.andi %[[cmpi1]], %[[cmpi0]]
    // CHECK: %[[c4:.*]] = arith.constant 4 : index
    // CHECK: %[[max:.*]] = arith.maxsi %[[sz2]], %[[c0]]
    // CHECK: %[[n:.*]] = arith.minsi %[[max]], %[[c4]]
    // CHECK: %[[s0:.*]] = arith.select %[[cond0]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c0]], %[[c0]], %[[c0]]], {{.*}}, 4, %[[s0]] bypassL1

    // CHECK: %[[cmpi2:.*]] = arith.cmpi slt, %[[c1]], %[[sz1]]
    // CHECK: %[[cond1:.*]] = arith.andi %[[cmpi2]], %[[cmpi0]]
    // CHECK: %[[s1:.*]] = arith.select %[[cond1]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c0]], %[[c1]], %[[c0]]], {{.*}}, 4, %[[s1]] bypassL1

    // CHECK: %[[cmpi3:.*]] = arith.cmpi slt, %[[c2]], %[[sz1]]
    // CHECK: %[[cond2:.*]] = arith.andi %[[cmpi3]], %[[cmpi0]]
    // CHECK: %[[s2:.*]] = arith.select %[[cond2]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c0]], %[[c2]], %[[c0]]], {{.*}}, 4, %[[s2]] bypassL1

    // CHECK: %[[cmpi4:.*]] = arith.cmpi slt, %[[c1]], %[[sz0]]
    // CHECK: %[[cond3:.*]] = arith.andi %[[cmpi1]], %[[cmpi4]]
    // CHECK: %[[s3:.*]] = arith.select %[[cond3]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c1]], %[[c0]], %[[c0]]], {{.*}}, 4, %[[s3]] bypassL1

    // CHECK: %[[cond4:.*]] = arith.andi %[[cmpi2]], %[[cmpi4]]
    // CHECK: %[[s4:.*]] = arith.select %[[cond4]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c1]], %[[c1]], %[[c0]]], {{.*}}, 4, %[[s4]] bypassL1

    // CHECK: %[[cond5:.*]] = arith.andi %[[cmpi3]], %[[cmpi4]]
    // CHECK: %[[s5:.*]] = arith.select %[[cond5]], %[[n]], %[[c0]]
    // CHECK: nvgpu.device_async_copy %[[a]][%[[c1]], %[[c2]], %[[c0]]], {{.*}}, 4, %[[s5]] bypassL1
    %mask = vector.create_mask %sz0, %sz1, %sz2 : vector<2x3x4xi1>
    %1 = vector.transfer_read %a[%c0, %c0, %c0], %cst_0, %mask {in_bounds = [true, true, true]} : memref<1024x1024x1024xf32>, vector<2x3x4xf32>
    vector.transfer_write %1, %0[%c0, %c0, %c0] {in_bounds = [true, true, true]} : vector<2x3x4xf32>, memref<4x32x16xf32, #gpu.address_space<workgroup>>

    return
  }

  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%variant_op: !transform.any_op {transform.readonly}) {
      %top_level_func = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.apply_patterns to %top_level_func {
        transform.apply_patterns.vector.transfer_to_scf max_transfer_rank = 1 full_unroll = true
      } : !transform.any_op
      transform.nvgpu.create_async_groups %top_level_func bypass_l1 : (!transform.any_op) -> (!transform.any_op)
      %top_level_func_2 = transform.structured.match ops{["func.func"]} in %variant_op : (!transform.any_op) -> !transform.any_op
      transform.apply_cse to %top_level_func_2 : !transform.any_op
      transform.yield
    }
  }
}
