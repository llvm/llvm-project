//===- IntrinsicsDirectX.td - Defines DirectX intrinsics ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines all of the DirectX-specific intrinsics.
//
//===----------------------------------------------------------------------===//

let TargetPrefix = "dx" in {

  def int_dx_thread_id
      : Intrinsic<[llvm_i32_ty], [llvm_i32_ty /*Index*/],
                  [IntrNoMem, IntrWillReturn, ImmArg<ArgIndex<0>>]>;

  def int_dx_group_id
      : Intrinsic<[llvm_i32_ty], [llvm_i32_ty /*Index*/],
                  [IntrNoMem, IntrWillReturn, ImmArg<ArgIndex<0>>]>;

  def int_dx_thread_id_in_group
      : Intrinsic<[llvm_i32_ty], [llvm_i32_ty /*Index*/],
                  [IntrNoMem, IntrWillReturn, ImmArg<ArgIndex<0>>]>;

  def int_dx_flattened_thread_id_in_group
      : Intrinsic<[llvm_i32_ty], [], [IntrNoMem, IntrWillReturn]>;

  // Create resource handle given binding information. Returns a `target("dx.")`
  // type appropriate for the kind of resource given a register space ID, lower
  // bound and range size of the binding, as well as an index and an indicator
  // whether that index may be non-uniform.
  def int_dx_resource_handlefrombinding
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_ptr_ty],
                              [IntrNoMem]>;

  // Create resource handle with implicit binding in given register space.
  // Returns a `target("dx.")` type appropriate for the kind of resource and
  // the range size and index of the binding.
  def int_dx_resource_handlefromimplicitbinding
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_ptr_ty],
                              [IntrNoMem]>;

  // Create resource handle from a descriptor heap. Returns a `target("dx.")`
  // type appropriate for the kind of resource given a heap index. Type of
  // heap is determined by the intrinsic's resource overload type.
  def int_dx_resource_handlefromheap
      : DefaultAttrsIntrinsic<[llvm_any_ty], [llvm_i32_ty], [IntrNoMem]>;

  def int_dx_resource_getpointer
      : DefaultAttrsIntrinsic<[llvm_anyptr_ty], [llvm_any_ty, llvm_any_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_dx_resource_getbasepointer
      : DefaultAttrsIntrinsic<[llvm_anyptr_ty], [llvm_any_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_dx_resource_nonuniformindex
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrNoMem]>;

  def int_dx_resource_load_typedbuffer
      : DefaultAttrsIntrinsic<[llvm_any_ty, llvm_i1_ty],
                              [llvm_any_ty, llvm_i32_ty], [IntrReadMem]>;

  def int_dx_resource_store_typedbuffer
      : DefaultAttrsIntrinsic<[], [llvm_any_ty, llvm_i32_ty, llvm_any_ty],
                              [IntrWriteMem]>;

  def int_dx_resource_load_rawbuffer
      : DefaultAttrsIntrinsic<[llvm_any_ty, llvm_i1_ty],
                              [llvm_any_ty, llvm_i32_ty, llvm_i32_ty],
                              [IntrReadMem]>;

  def int_dx_resource_store_rawbuffer
      : DefaultAttrsIntrinsic<
            [], [llvm_any_ty, llvm_i32_ty, llvm_i32_ty, llvm_any_ty],
            [IntrWriteMem]>;

  // Atomic read-modify-write on a UAV resource element. Emitted by
  // DXILResourceAccess from an `atomicrmw` on a `dx.resource.getpointer`
  // result, and lowered by DXILOpLowering to the DXIL `AtomicBinOp` op (78).
  // Args: handle, AtomicBinOpCode, coord0, coord1, coord2, new value. Returns
  //       the original value. Buffer accesses use coord0 as the element index
  //       and coord1 as the byte offset into a struct, while texture accesses
  //       use one coordinate per texture dimension. Unused coordinates are
  //       poison.
  def int_dx_resource_atomic_binop
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_i32_ty /*AtomicBinOpCode*/,
                               llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                               LLVMMatchType<0>],
                              [ImmArg<ArgIndex<1>>]>;

  // Atomic compare-exchange on a UAV resource element. Emitted by
  // DXILResourceAccess from a `cmpxchg` on a `dx.resource.getpointer` result,
  // and lowered by DXILOpLowering to the DXIL `AtomicCompareExchange` op (79).
  // Args: handle, coord0, coord1, coord2, compare value, new value. Returns
  //       the original value. Buffer accesses use coord0 as the element index
  //       and coord1 as the byte offset into a struct, while texture accesses
  //       use one coordinate per texture dimension. Unused coordinates are
  //       poison.
  def int_dx_resource_atomic_compare_exchange
      : DefaultAttrsIntrinsic<[llvm_any_ty], [llvm_any_ty, llvm_i32_ty,
                                              llvm_i32_ty, llvm_i32_ty,
                                              LLVMMatchType<0>,
                                              LLVMMatchType<0>]>;

  // dx.resource.load.cbufferrow encodes the number of elements returned in the
  // function name. The total size of the return should always be 128 bits.
  def int_dx_resource_load_cbufferrow_8
      : DefaultAttrsIntrinsic<[llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_any_ty],
                              [llvm_any_ty, llvm_i32_ty], [IntrReadMem]>;

  def int_dx_resource_load_cbufferrow_4
      : DefaultAttrsIntrinsic<[llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty],
                              [llvm_any_ty, llvm_i32_ty], [IntrReadMem]>;

  def int_dx_resource_load_cbufferrow_2
      : DefaultAttrsIntrinsic<[llvm_any_ty, llvm_any_ty],
                              [llvm_any_ty, llvm_i32_ty], [IntrReadMem]>;

  def int_dx_resource_updatecounter
      : DefaultAttrsIntrinsic<[llvm_i32_ty],
                              [llvm_any_ty, llvm_i8_ty /*Increment*/],
                              [IntrInaccessibleMemOrArgMemOnly,
                               ImmArg<ArgIndex<1>>]>;

  def int_dx_resource_getdimensions_x
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_any_ty], [IntrReadMem]>;

  def int_dx_resource_getdimensions_xy
      : DefaultAttrsIntrinsic<[llvm_v2i32_ty], [llvm_any_ty], [IntrReadMem]>;

  def int_dx_resource_getdimensions_levels_xy
      : DefaultAttrsIntrinsic<[llvm_v3i32_ty], [llvm_any_ty, llvm_i32_ty],
                              [IntrReadMem]>;

  def int_dx_resource_sample
      : DefaultAttrsIntrinsic<
            [llvm_any_ty], [llvm_any_ty, llvm_any_ty, llvm_any_ty, llvm_any_ty],
            [IntrReadMem, IntrConvergent]>;

  def int_dx_resource_sample_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_float_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_dx_resource_samplebias
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_dx_resource_samplebias_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty, llvm_float_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_dx_resource_samplegrad
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_any_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_dx_resource_samplegrad_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty],
                              [IntrReadMem]>;

  def int_dx_resource_samplelevel
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_dx_resource_load_level
      : DefaultAttrsIntrinsic<
            [llvm_any_ty], [llvm_any_ty, llvm_any_ty, llvm_any_ty, llvm_any_ty],
            [IntrReadMem]>;

  def int_dx_resource_load_ms
      : DefaultAttrsIntrinsic<
            [llvm_any_ty], [llvm_any_ty, llvm_any_ty, llvm_i32_ty, llvm_any_ty],
            [IntrReadMem]>;

  def int_dx_resource_store_texture
      : DefaultAttrsIntrinsic<[], [llvm_any_ty, llvm_any_ty, llvm_any_ty],
                              [IntrWriteMem]>;

  def int_dx_resource_calculate_lod
      : DefaultAttrsIntrinsic<[llvm_float_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_dx_resource_calculate_lod_unclamped
      : DefaultAttrsIntrinsic<[llvm_float_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_dx_resource_samplecmp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_dx_resource_samplecmp_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty, llvm_float_ty],
                              [IntrReadMem]>;

  def int_dx_resource_samplecmplevelzero
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_dx_resource_gather
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_i32_ty /*Component*/, llvm_any_ty],
                              [IntrReadMem, ImmArg<ArgIndex<3>>]>;

  def int_dx_resource_gather_cmp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_i32_ty /*Component*/,
                               llvm_any_ty],
                              [IntrReadMem, ImmArg<ArgIndex<4>>]>;

  // Cast between target extension handle types and dxil-style opaque handles
  def int_dx_resource_casthandle : Intrinsic<[llvm_any_ty], [llvm_any_ty]>;

  def int_dx_asdouble
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_double_ty>],
                              [llvm_anyint_ty, LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_uclamp : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                                            [LLVMMatchType<0>, LLVMMatchType<0>,
                                             LLVMMatchType<0>],
                                            [IntrNoMem]>;

  def int_dx_sclamp : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                                            [LLVMMatchType<0>, LLVMMatchType<0>,
                                             LLVMMatchType<0>],
                                            [IntrNoMem]>;

  def int_dx_nclamp : DefaultAttrsIntrinsic<[llvm_anyfloat_ty],
                                            [LLVMMatchType<0>, LLVMMatchType<0>,
                                             LLVMMatchType<0>],
                                            [IntrNoMem]>;

  def int_dx_saturate
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_dot2 : DefaultAttrsIntrinsic<[LLVMMatchType<0>],
                                          [llvm_anyfloat_ty, LLVMMatchType<0>,
                                           LLVMMatchType<0>, LLVMMatchType<0>],
                                          [IntrNoMem, Commutative]>;

  def int_dx_dot3 : DefaultAttrsIntrinsic<[LLVMMatchType<0>],
                                          [llvm_anyfloat_ty, LLVMMatchType<0>,
                                           LLVMMatchType<0>, LLVMMatchType<0>,
                                           LLVMMatchType<0>, LLVMMatchType<0>],
                                          [IntrNoMem, Commutative]>;

  def int_dx_dot4 : DefaultAttrsIntrinsic<[LLVMMatchType<0>],
                                          [llvm_anyfloat_ty, LLVMMatchType<0>,
                                           LLVMMatchType<0>, LLVMMatchType<0>,
                                           LLVMMatchType<0>, LLVMMatchType<0>,
                                           LLVMMatchType<0>, LLVMMatchType<0>],
                                          [IntrNoMem, Commutative]>;

  def int_dx_fdot : DefaultAttrsIntrinsic<[LLVMVectorElementType<0>],
                                          [llvm_anyfloat_ty,
                                           LLVMScalarOrSameVectorWidth<
                                               0, LLVMVectorElementType<0>>],
                                          [IntrNoMem, Commutative]>;

  def int_dx_sdot : DefaultAttrsIntrinsic<[LLVMVectorElementType<0>],
                                          [llvm_anyint_ty,
                                           LLVMScalarOrSameVectorWidth<
                                               0, LLVMVectorElementType<0>>],
                                          [IntrNoMem, Commutative]>;

  def int_dx_udot : DefaultAttrsIntrinsic<[LLVMVectorElementType<0>],
                                          [llvm_anyint_ty,
                                           LLVMScalarOrSameVectorWidth<
                                               0, LLVMVectorElementType<0>>],
                                          [IntrNoMem, Commutative]>;

  def int_dx_dot2add
      : DefaultAttrsIntrinsic<[llvm_float_ty],
                              [llvm_float_ty, llvm_half_ty, llvm_half_ty,
                               llvm_half_ty, llvm_half_ty],
                              [IntrNoMem, Commutative]>;

  def int_dx_dot4add_i8packed
      : DefaultAttrsIntrinsic<[llvm_i32_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                              [IntrNoMem]>;

  def int_dx_dot4add_u8packed
      : DefaultAttrsIntrinsic<[llvm_i32_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                              [IntrNoMem]>;

  def int_dx_frac
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_isfinite
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_isinf
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_isnan
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_legacyf16tof32
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_float_ty>],
                              [llvm_anyint_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_legacyf32tof16
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_imad
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_umad
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_wave_prefix_bit_count
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i1_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_dx_rsqrt
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_wave_active_countbits
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i1_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_dx_wave_all_equal
      : DefaultAttrsIntrinsic<
            [LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>], [llvm_any_ty],
            [IntrConvergent, IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_wave_all : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_i1_ty],
                                              [IntrConvergent, IntrNoMem]>;

  def int_dx_wave_any : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_i1_ty],
                                              [IntrConvergent, IntrNoMem]>;

  def int_dx_wave_ballot
      : DefaultAttrsIntrinsic<[llvm_anyint_ty, LLVMMatchType<0>,
                               LLVMMatchType<0>, LLVMMatchType<0>],
                              [llvm_i1_ty], [IntrConvergent, IntrNoMem]>;

  def int_dx_wave_getlaneindex
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrConvergent, IntrNoMem]>;

  def int_dx_wave_reduce_or
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_xor
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_and
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_max
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_umax
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_min
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_umin
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_sum
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_reduce_usum
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_product
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_uproduct
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_is_first_lane
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [], [IntrConvergent]>;

  def int_dx_wave_readlane
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_readlane_first
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_get_lane_count
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrConvergent]>;

  def int_dx_wave_prefix_sum
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  // Scalar mask words preserve the lane mask during vector scalarization.
  def int_dx_wave_multi_prefix_bit_and
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_multi_prefix_bit_or
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_multi_prefix_bit_xor
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_multi_prefix_bit_count
      : DefaultAttrsIntrinsic<[llvm_i32_ty],
                              [llvm_i1_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_dx_wave_multi_prefix_product
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_multi_prefix_uproduct
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_multi_prefix_sum
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_multi_prefix_usum
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_prefix_usum
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_prefix_product
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_wave_prefix_uproduct
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_quad_all
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_i1_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_dx_quad_read_across_x
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_quad_read_across_y
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_quad_read_across_diagonal
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_dx_sign
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_any_ty], [IntrNoMem]>;

  def int_dx_splitdouble
      : DefaultAttrsIntrinsic<[llvm_anyint_ty, LLVMMatchType<0>],
                              [LLVMScalarOrSameVectorWidth<0, llvm_double_ty>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_imul
      : DefaultAttrsIntrinsic<[llvm_anyint_ty, LLVMMatchType<0>],
                              [LLVMMatchType<0>, LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_umul
      : DefaultAttrsIntrinsic<[llvm_anyint_ty, LLVMMatchType<0>],
                              [LLVMMatchType<0>, LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_discard : DefaultAttrsIntrinsic<[], [llvm_i1_ty], []>;

  def int_dx_ddx_coarse
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_ddy_coarse
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_ddx_fine
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_ddy_fine
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_firstbituhigh
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_anyint_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_firstbitshigh
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_anyint_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_firstbitlow
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_anyint_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_dx_all_memory_barrier
      : DefaultAttrsIntrinsic<[], [], [IntrConvergent]>;

  def int_dx_all_memory_barrier_with_group_sync
      : DefaultAttrsIntrinsic<[], [], [IntrConvergent]>;

  def int_dx_device_memory_barrier
      : DefaultAttrsIntrinsic<[], [], [IntrConvergent]>;

  def int_dx_device_memory_barrier_with_group_sync
      : DefaultAttrsIntrinsic<[], [], [IntrConvergent]>;

  def int_dx_group_memory_barrier
      : DefaultAttrsIntrinsic<[], [], [IntrConvergent]>;

  def int_dx_group_memory_barrier_with_group_sync
      : DefaultAttrsIntrinsic<[], [], [IntrConvergent]>;

  def int_dx_barrier_by_memory_type
      : DefaultAttrsIntrinsic<[],
                              [llvm_i32_ty /*MemoryTypeFlags*/,
                               llvm_i32_ty /*SemanticFlags*/],
                              [IntrConvergent, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<1>>]>;

  def int_dx_barrier_by_memory_handle
      : DefaultAttrsIntrinsic<[],
                              [llvm_any_ty, llvm_i32_ty /*SemanticFlags*/],
                              [IntrConvergent, ImmArg<ArgIndex<1>>]>;

  def int_dx_load_input
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_i32_ty /*SigElementId*/,
                               llvm_i32_ty /*RowIndex*/,
                               llvm_i8_ty /*ColIndex*/,
                               llvm_i32_ty /*GsVertexOrPrimIndex*/],
                              [IntrConvergent, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<2>>]>;

  def int_dx_store_output
      : DefaultAttrsIntrinsic<[],
                              [llvm_i32_ty /*SigElementId*/,
                               llvm_i32_ty /*RowIndex*/,
                               llvm_i8_ty /*ColIndex*/, llvm_any_ty /*Value*/],
                              [IntrConvergent, ImmArg<ArgIndex<0>>,
                               ImmArg<ArgIndex<2>>]>;

  def int_dx_start_vertex_location
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;

  def int_dx_start_instance_location
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;

  def int_dx_sample_index
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;

  def int_dx_view_id
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;

def int_dx_isdebuggingenabled
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [], []>;

  def int_dx_coverage
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;

  def int_dx_inner_coverage
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [], [IntrNoMem]>;

  // Inline ray tracing. A ray query is represented by an i32 handle.
  // allocate(RayQueryFlags) -> RayQuery
  def int_dx_rayquery_allocate
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i32_ty], []>;

  // trace_ray_inline(RayQuery, AccelerationStructure, RayFlags, InstanceMask,
  //                  OriginX, OriginY, OriginZ, TMin,
  //                  DirX, DirY, DirZ, TMax)
  def int_dx_rayquery_trace_ray_inline
      : DefaultAttrsIntrinsic<
            [],
            [llvm_i32_ty, llvm_any_ty, llvm_i32_ty, llvm_i32_ty, llvm_float_ty,
             llvm_float_ty, llvm_float_ty, llvm_float_ty, llvm_float_ty,
             llvm_float_ty, llvm_float_ty, llvm_float_ty],
            []>;

  def int_dx_rayquery_proceed
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_i32_ty], []>;

  def int_dx_rayquery_committed_status
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrReadMem]>;
}
