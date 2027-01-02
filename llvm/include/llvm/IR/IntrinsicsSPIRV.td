//===- IntrinsicsSPIRV.td - Defines SPIRV intrinsics -------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines all of the SPIRV-specific intrinsics.
//
//===----------------------------------------------------------------------===//

def generic_ptr_ty : LLVMQualPointerType<4>;

let TargetPrefix = "spv" in {
  def int_spv_assign_type : Intrinsic<[], [llvm_any_ty, llvm_metadata_ty]>;

  def int_spv_assign_ptr_type
      : Intrinsic<[], [llvm_any_ty, llvm_metadata_ty, llvm_i32_ty],
                  [ImmArg<ArgIndex<2>>]>;

  def int_spv_assign_name : Intrinsic<[], [llvm_any_ty, llvm_metadata_ty]>;

  def int_spv_assign_decoration
      : Intrinsic<[], [llvm_any_ty, llvm_metadata_ty]>;

  def int_spv_value_md : Intrinsic<[], [llvm_metadata_ty]>;

  def int_spv_track_constant
      : Intrinsic<[llvm_any_ty], [llvm_any_ty, llvm_metadata_ty]>;

  def int_spv_init_global : Intrinsic<[], [llvm_any_ty, llvm_any_ty]>;

  def int_spv_unref_global : Intrinsic<[], [llvm_any_ty]>;

  def int_spv_gep
      : Intrinsic<[llvm_any_ty], [llvm_i1_ty, llvm_any_ty, llvm_vararg_ty],
                  [ImmArg<ArgIndex<0>>]>;

  def int_spv_load
      : Intrinsic<[llvm_i32_ty], [llvm_anyptr_ty, llvm_i16_ty, llvm_i32_ty],
                  [ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;

  def int_spv_atomic_load
      : Intrinsic<[llvm_i32_ty], [llvm_anyptr_ty, llvm_i16_ty, llvm_i8_ty],
                  [ImmArg<ArgIndex<1>>, ImmArg<ArgIndex<2>>]>;

  def int_spv_store
      : Intrinsic<[], [llvm_any_ty, llvm_anyptr_ty, llvm_i16_ty, llvm_i32_ty],
                  [ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<3>>]>;

  def int_spv_atomic_store
      : Intrinsic<[], [llvm_any_ty, llvm_anyptr_ty, llvm_i16_ty, llvm_i8_ty],
                  [ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<3>>]>;

  def int_spv_extractv
      : Intrinsic<[llvm_any_ty], [llvm_i32_ty, llvm_vararg_ty]>;

  def int_spv_insertv
      : Intrinsic<[llvm_i32_ty], [llvm_i32_ty, llvm_any_ty, llvm_vararg_ty]>;

  def int_spv_extractelt
      : Intrinsic<[llvm_any_ty], [llvm_any_ty, llvm_anyint_ty]>;

  def int_spv_insertelt
      : Intrinsic<[llvm_any_ty], [llvm_any_ty, llvm_any_ty, llvm_anyint_ty]>;

  def int_spv_const_composite : Intrinsic<[llvm_any_ty], [llvm_vararg_ty]>;

  def int_spv_bitcast : Intrinsic<[llvm_any_ty], [llvm_any_ty]>;

  def int_spv_ptrcast
      : Intrinsic<[llvm_any_ty], [llvm_any_ty, llvm_metadata_ty, llvm_i32_ty],
                  [ImmArg<ArgIndex<2>>]>;

  def int_spv_switch : Intrinsic<[], [llvm_any_ty, llvm_vararg_ty]>;

  def int_spv_loop_merge : Intrinsic<[], [llvm_vararg_ty]>;

  def int_spv_loop_control_intel : Intrinsic<[], [llvm_vararg_ty]>;

  def int_spv_selection_merge
      : Intrinsic<[], [llvm_any_ty, llvm_i32_ty], [ImmArg<ArgIndex<1>>]>;

  def int_spv_cmpxchg : Intrinsic<[llvm_i32_ty], [llvm_any_ty, llvm_vararg_ty]>;

  def int_spv_unreachable : Intrinsic<[], []>;

  def int_spv_abort : Intrinsic<[], [llvm_any_ty], [IntrNoReturn]>;

  def int_spv_alloca
      : Intrinsic<[llvm_any_ty], [llvm_i32_ty], [ImmArg<ArgIndex<0>>]>;

  def int_spv_alloca_array
      : Intrinsic<[llvm_any_ty], [llvm_anyint_ty, llvm_i32_ty],
                  [ImmArg<ArgIndex<1>>]>;

  def int_spv_undef : Intrinsic<[llvm_i32_ty], []>;

  def int_spv_poison : Intrinsic<[llvm_any_ty], [], [IntrNoMem]>;

  def int_spv_freeze : Intrinsic<[llvm_any_ty], [LLVMMatchType<0>]>;

  def int_spv_inline_asm
      : Intrinsic<[], [llvm_metadata_ty, llvm_metadata_ty, llvm_vararg_ty]>;

  def int_spv_named_boolean_spec_constant
      : Intrinsic<[llvm_i1_ty], [llvm_i32_ty, llvm_i1_ty, llvm_metadata_ty],
                  [ImmArg<ArgIndex<0>>, ImmArg<ArgIndex<1>>]>;
  // TODO: possibly add intrinsics for other types of Spec Constants and a
  //       corresponding Clang builtin.

  // Masked Gather/Scatter (SPV_INTEL_masked_gather_scatter)
  def int_spv_masked_gather
      : Intrinsic<[llvm_any_ty],
                  [llvm_any_ty, llvm_i32_ty, llvm_any_ty, llvm_any_ty],
                  [IntrReadMem, IntrWillReturn, ImmArg<ArgIndex<1>>]>;

  def int_spv_masked_scatter
      : Intrinsic<[], [llvm_any_ty, llvm_any_ty, llvm_i32_ty, llvm_any_ty],
                  [IntrWriteMem, IntrWillReturn, ImmArg<ArgIndex<2>>]>;

  // Conversions to and from an encoded floating-point type (e.g.
  // SPV_EXT_float8). The integer operand or result carries the bits of the
  // encoded value. Immediate operands: FPEncoding, FPRoundingMode, saturation.
  def int_spv_convert_to_arbitrary_fp
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [llvm_anyfloat_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i1_ty],
                              [IntrNoMem, ImmArg<ArgIndex<1>>,
                               ImmArg<ArgIndex<2>>, ImmArg<ArgIndex<3>>]>;

  def int_spv_convert_from_arbitrary_fp
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty],
                              [llvm_anyint_ty, llvm_i32_ty],
                              [IntrNoMem, ImmArg<ArgIndex<1>>]>;

  // Expect, Assume Intrinsics
  def int_spv_assume : Intrinsic<[], [llvm_i1_ty]>;

  def int_spv_expect
      : Intrinsic<[llvm_anyint_ty], [LLVMMatchType<0>, LLVMMatchType<0>]>;

  // Memory Use Markers
  def int_spv_lifetime_start
      : Intrinsic<[], [llvm_i64_ty, llvm_anyptr_ty],
                  [IntrArgMemOnly, IntrWillReturn, NoCapture<ArgIndex<1>>,
                   ImmArg<ArgIndex<0>>]>;

  def int_spv_lifetime_end
      : Intrinsic<[], [llvm_i64_ty, llvm_anyptr_ty],
                  [IntrArgMemOnly, IntrWillReturn, NoCapture<ArgIndex<1>>,
                   ImmArg<ArgIndex<0>>]>;

  // Ideally we should use the SPIR-V terminology for SPIR-V intrinsics.
  def int_spv_thread_id
      : Intrinsic<[llvm_anyint_ty], [llvm_i32_ty], [IntrNoMem, IntrWillReturn]>;

  def int_spv_group_id
      : Intrinsic<[llvm_anyint_ty], [llvm_i32_ty], [IntrNoMem, IntrWillReturn]>;

  def int_spv_thread_id_in_group
      : Intrinsic<[llvm_anyint_ty], [llvm_i32_ty], [IntrNoMem, IntrWillReturn]>;

  def int_spv_workgroup_size
      : Intrinsic<[llvm_anyint_ty], [llvm_i32_ty], [IntrNoMem, IntrWillReturn]>;

  def int_spv_global_size
      : Intrinsic<[llvm_anyint_ty], [llvm_i32_ty], [IntrNoMem, IntrWillReturn]>;

  def int_spv_global_offset
      : Intrinsic<[llvm_anyint_ty], [llvm_i32_ty], [IntrNoMem, IntrWillReturn]>;

  def int_spv_num_workgroups
      : Intrinsic<[llvm_anyint_ty], [llvm_i32_ty], [IntrNoMem, IntrWillReturn]>;

  def int_spv_subgroup_size
      : ClangBuiltin<"__builtin_spirv_subgroup_size">,
        Intrinsic<[llvm_i32_ty], [],
                  [NoUndef<RetIndex>, IntrNoMem, IntrWillReturn]>;

  def int_spv_num_subgroups
      : ClangBuiltin<"__builtin_spirv_num_subgroups">,
        Intrinsic<[llvm_i32_ty], [],
                  [NoUndef<RetIndex>, IntrNoMem, IntrWillReturn]>;

  def int_spv_subgroup_id
      : ClangBuiltin<"__builtin_spirv_subgroup_id">,
        Intrinsic<[llvm_i32_ty], [],
                  [NoUndef<RetIndex>, IntrNoMem, IntrWillReturn]>;

  def int_spv_subgroup_local_invocation_id
      : ClangBuiltin<"__builtin_spirv_subgroup_local_invocation_id">,
        Intrinsic<[llvm_i32_ty], [],
                  [NoUndef<RetIndex>, IntrNoMem, IntrWillReturn]>;

  def int_spv_subgroup_max_size
      : ClangBuiltin<"__builtin_spirv_subgroup_max_size">,
        Intrinsic<[llvm_i32_ty], [],
                  [NoUndef<RetIndex>, IntrNoMem, IntrWillReturn]>;

  def int_spv_flattened_thread_id_in_group
      : Intrinsic<[llvm_i32_ty], [], [IntrNoMem, IntrWillReturn]>;

  def int_spv_all
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_any_ty], [IntrNoMem]>;

  def int_spv_any
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_any_ty], [IntrNoMem]>;

  def int_spv_degrees
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>], [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_distance : DefaultAttrsIntrinsic<
                             [LLVMVectorElementType<0>],
                             [llvm_anyfloat_ty, LLVMMatchType<0>], [IntrNoMem]>;

  def int_spv_faceforward
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>],
                              [llvm_anyfloat_ty, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem]>;

  def int_spv_frac
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>], [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_isinf
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_isnan
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_isfinite
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_isnormal
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>],
                              [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_lerp
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>],
                              [llvm_anyfloat_ty, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_length : DefaultAttrsIntrinsic<[LLVMVectorElementType<0>],
                                             [llvm_anyfloat_ty], [IntrNoMem]>;

  def int_spv_normalize
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>], [llvm_anyfloat_ty],
                              [IntrNoMem]>;

  def int_spv_reflect : DefaultAttrsIntrinsic<
                            [LLVMMatchType<0>],
                            [llvm_anyfloat_ty, LLVMMatchType<0>], [IntrNoMem]>;

  def int_spv_refract
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>],
                              [llvm_anyfloat_ty, LLVMMatchType<0>,
                               llvm_anyfloat_ty],
                              [IntrNoMem]>;

  def int_spv_rsqrt
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>], [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_saturate
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_smoothstep
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>],
                              [llvm_anyfloat_ty, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_fdot : DefaultAttrsIntrinsic<[LLVMVectorElementType<0>],
                                           [llvm_anyfloat_ty,
                                            LLVMScalarOrSameVectorWidth<
                                                0, LLVMVectorElementType<0>>],
                                           [IntrNoMem, Commutative]>;

  def int_spv_sdot : DefaultAttrsIntrinsic<[LLVMVectorElementType<0>],
                                           [llvm_anyint_ty,
                                            LLVMScalarOrSameVectorWidth<
                                                0, LLVMVectorElementType<0>>],
                                           [IntrNoMem, Commutative]>;

  def int_spv_udot : DefaultAttrsIntrinsic<[LLVMVectorElementType<0>],
                                           [llvm_anyint_ty,
                                            LLVMScalarOrSameVectorWidth<
                                                0, LLVMVectorElementType<0>>],
                                           [IntrNoMem, Commutative]>;

  def int_spv_dot4add_i8packed
      : DefaultAttrsIntrinsic<[llvm_i32_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                              [IntrNoMem]>;

  def int_spv_dot4add_u8packed
      : DefaultAttrsIntrinsic<[llvm_i32_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty],
                              [IntrNoMem]>;

  def int_spv_subgroup_prefix_bit_count
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i1_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_spv_wave_active_countbits
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i1_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_spv_wave_all_equal
      : DefaultAttrsIntrinsic<
            [LLVMScalarOrSameVectorWidth<0, llvm_i1_ty>], [llvm_any_ty],
            [IntrConvergent, IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_wave_all : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_i1_ty],
                                               [IntrConvergent, IntrNoMem]>;

  def int_spv_wave_any : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_i1_ty],
                                               [IntrConvergent, IntrNoMem]>;

  def int_spv_wave_reduce_or
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_reduce_xor
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_reduce_and
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_subgroup_ballot
      : ClangBuiltin<"__builtin_spirv_subgroup_ballot">,
        DefaultAttrsIntrinsic<[llvm_v4i32_ty], [llvm_i1_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_spv_wave_reduce_umax
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_reduce_max
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_reduce_min
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_reduce_umin
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_reduce_sum
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_product
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_is_first_lane
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [], [IntrConvergent]>;

  def int_spv_wave_readlane
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_readlane_first
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_prefix_sum
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_subgroup_multi_prefix_bit_and
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_subgroup_multi_prefix_bit_or
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_subgroup_multi_prefix_bit_xor
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_subgroup_multi_prefix_product
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_subgroup_multi_prefix_sum
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [LLVMMatchType<0>, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_i32_ty],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_wave_prefix_product
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_quad_all
      : DefaultAttrsIntrinsic<[llvm_i1_ty], [llvm_i1_ty],
                              [IntrConvergent, IntrNoMem]>;

  def int_spv_quad_read_across_x
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_quad_read_across_y
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_quad_read_across_diagonal
      : DefaultAttrsIntrinsic<[llvm_any_ty], [LLVMMatchType<0>],
                              [IntrConvergent, IntrNoMem,
                               IntrTriviallyScalarizable]>;

  def int_spv_sign : DefaultAttrsIntrinsic<
                         [LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                         [llvm_any_ty], [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_radians
      : DefaultAttrsIntrinsic<[LLVMMatchType<0>], [llvm_anyfloat_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  // Barriers synchronize with other invocations, so they must not be
  // IntrNoSync (a DefaultAttrsIntrinsic default).
  def int_spv_all_memory_barrier
      : Intrinsic<[], [], [IntrConvergent, IntrNoCallback, IntrNoFree,
                           IntrWillReturn]>;

  def int_spv_all_memory_barrier_with_group_sync
      : Intrinsic<[], [], [IntrConvergent, IntrNoCallback, IntrNoFree,
                           IntrWillReturn]>;

  def int_spv_device_memory_barrier
      : Intrinsic<[], [], [IntrConvergent, IntrNoCallback, IntrNoFree,
                           IntrWillReturn]>;

  def int_spv_device_memory_barrier_with_group_sync
      : Intrinsic<[], [], [IntrConvergent, IntrNoCallback, IntrNoFree,
                           IntrWillReturn]>;

  def int_spv_group_memory_barrier
      : Intrinsic<[], [], [IntrConvergent, IntrNoCallback, IntrNoFree,
                           IntrWillReturn]>;

  def int_spv_group_memory_barrier_with_group_sync
      : ClangBuiltin<"__builtin_spirv_group_barrier">,
        Intrinsic<[], [], [IntrConvergent, IntrNoCallback, IntrNoFree,
                           IntrWillReturn]>;

  def int_spv_discard : DefaultAttrsIntrinsic<[], [], []>;

  def int_spv_ddx
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_ddy
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_ddx_coarse
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_ddy_coarse
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_ddx_fine
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_ddy_fine
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_fwidth
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_uclamp
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_sclamp
      : DefaultAttrsIntrinsic<[llvm_anyint_ty],
                              [LLVMMatchType<0>, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_nclamp
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty],
                              [LLVMMatchType<0>, LLVMMatchType<0>,
                               LLVMMatchType<0>],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  // Create resource handle given the binding information. Returns a
  // type appropriate for the kind of resource given the set id, binding id,
  // array size of the binding, as well as an index and an indicator
  // whether that index may be non-uniform.
  def int_spv_resource_handlefrombinding
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_ptr_ty],
                              [IntrNoMem]>;

  // Identical to int_spv_resource_handlefrombinding but uses string
  // literal metadata to carry the name.
  def int_spv_resource_handlefrombinding_mdname
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_metadata_ty],
                              [IntrNoMem]>;

  def int_spv_resource_handlefromimplicitbinding
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_ptr_ty],
                              [IntrNoMem]>;

  def int_spv_resource_handlefromimplicitbinding_mdname
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_i32_ty, llvm_i32_ty, llvm_i32_ty,
                               llvm_i32_ty, llvm_metadata_ty],
                              [IntrNoMem]>;

  def int_spv_resource_counterhandlefromimplicitbinding
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_i32_ty, llvm_i32_ty],
                              [IntrNoMem, IntrConvergent]>;

  def int_spv_resource_counterhandlefrombinding
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_i32_ty, llvm_i32_ty],
                              [IntrNoMem, IntrConvergent]>;

  def int_spv_resource_handlefromheap
      : DefaultAttrsIntrinsic<[llvm_any_ty], [llvm_i32_ty], [IntrNoMem]>;

  def int_spv_resource_counterhandlefromheap
      : DefaultAttrsIntrinsic<[llvm_any_ty], [llvm_any_ty],
                              [IntrNoMem, IntrConvergent]>;

  def int_spv_firstbituhigh
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_anyint_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_firstbitshigh
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_anyint_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_firstbitlow
      : DefaultAttrsIntrinsic<[LLVMScalarOrSameVectorWidth<0, llvm_i32_ty>],
                              [llvm_anyint_ty],
                              [IntrNoMem, IntrTriviallyScalarizable]>;

  def int_spv_resource_updatecounter
      : DefaultAttrsIntrinsic<[llvm_i32_ty],
                              [llvm_any_ty, llvm_i8_ty /*Increment*/],
                              [IntrInaccessibleMemOrArgMemOnly,
                               ImmArg<ArgIndex<1>>]>;

  def int_spv_resource_getdimensions_x
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_any_ty], [IntrReadMem]>;

  def int_spv_resource_getdimensions_xy
      : DefaultAttrsIntrinsic<[llvm_v2i32_ty], [llvm_any_ty], [IntrReadMem]>;

  def int_spv_resource_getdimensions_xyz
      : DefaultAttrsIntrinsic<[llvm_v3i32_ty], [llvm_any_ty], [IntrReadMem]>;

  def int_spv_resource_getdimensions_levels_x
      : DefaultAttrsIntrinsic<[llvm_v2i32_ty], [llvm_any_ty, llvm_i32_ty],
                              [IntrReadMem]>;

  def int_spv_resource_getdimensions_levels_xy
      : DefaultAttrsIntrinsic<[llvm_v3i32_ty], [llvm_any_ty, llvm_i32_ty],
                              [IntrReadMem]>;

  def int_spv_resource_getdimensions_levels_xyz
      : DefaultAttrsIntrinsic<[llvm_v4i32_ty], [llvm_any_ty, llvm_i32_ty],
                              [IntrReadMem]>;

  def int_spv_resource_getdimensions_ms_xy
      : DefaultAttrsIntrinsic<[llvm_v3i32_ty], [llvm_any_ty], [IntrReadMem]>;

  def int_spv_resource_getdimensions_ms_xyz
      : DefaultAttrsIntrinsic<[llvm_v4i32_ty], [llvm_any_ty], [IntrReadMem]>;

  def int_spv_resource_sample
      : DefaultAttrsIntrinsic<
            [llvm_any_ty], [llvm_any_ty, llvm_any_ty, llvm_any_ty, llvm_any_ty],
            [IntrReadMem, IntrConvergent]>;

  def int_spv_resource_sample_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_float_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_spv_resource_samplebias
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_spv_resource_samplebias_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty, llvm_float_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_spv_resource_samplegrad
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_any_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_spv_resource_samplegrad_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty],
                              [IntrReadMem]>;

  def int_spv_resource_samplelevel
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_spv_resource_load_level
      : DefaultAttrsIntrinsic<
            [llvm_any_ty], [llvm_any_ty, llvm_any_ty, llvm_any_ty, llvm_any_ty],
            [IntrReadMem]>;

  def int_spv_resource_load_ms
      : DefaultAttrsIntrinsic<
            [llvm_any_ty], [llvm_any_ty, llvm_any_ty, llvm_i32_ty, llvm_any_ty],
            [IntrReadMem]>;

  def int_spv_resource_samplecmp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_spv_resource_samplecmp_clamp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty, llvm_float_ty],
                              [IntrReadMem]>;

  def int_spv_resource_samplecmplevelzero
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_spv_resource_calculate_lod
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_spv_resource_calculate_lod_unclamped
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty],
                              [IntrReadMem, IntrConvergent]>;

  def int_spv_resource_gather
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_i32_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_spv_resource_gather_cmp
      : DefaultAttrsIntrinsic<[llvm_any_ty],
                              [llvm_any_ty, llvm_any_ty, llvm_any_ty,
                               llvm_float_ty, llvm_any_ty],
                              [IntrReadMem]>;

  def int_spv_resource_getpointer
      : DefaultAttrsIntrinsic<[llvm_anyptr_ty], [llvm_any_ty, llvm_any_ty],
                              [IntrNoMem, IntrConvergent]>;

  def int_spv_resource_getbasepointer
      : DefaultAttrsIntrinsic<[llvm_anyptr_ty], [llvm_any_ty],
                              [IntrNoMem, IntrConvergent]>;

  def int_spv_pushconstant_getpointer
      : DefaultAttrsIntrinsic<[llvm_anyptr_ty], [llvm_any_ty], [IntrNoMem]>;

  def int_spv_resource_nonuniformindex
      : DefaultAttrsIntrinsic<[llvm_i32_ty], [llvm_i32_ty], [IntrNoMem]>;

  // Read a value from the image buffer. It does not translate directly to a
  // single OpImageRead because the result type is not necessarily a 4 element
  // vector.
  def int_spv_resource_load_typedbuffer
      : DefaultAttrsIntrinsic<[llvm_any_ty], [llvm_any_ty, llvm_i32_ty]>;

  // Write a value to the image buffer. Translates directly to a single
  // OpImageWrite.
  def int_spv_resource_store_typedbuffer
      : DefaultAttrsIntrinsic<[], [llvm_any_ty, llvm_i32_ty,
                                   llvm_anyvector_ty]>;

  // Memory aliasing intrinsics
  def int_spv_assign_aliasing_decoration
      : Intrinsic<[], [llvm_any_ty, llvm_i32_ty, llvm_metadata_ty],
                  [ImmArg<ArgIndex<1>>]>;

  // FPMaxErrorDecorationINTEL
  def int_spv_assign_fpmaxerror_decoration
      : Intrinsic<[], [llvm_any_ty, llvm_metadata_ty]>;

  // Convert between the generic storage class and a concrete one.
  def int_spv_generic_cast_to_ptr_explicit
      : DefaultAttrsIntrinsic<[llvm_anyptr_ty], [generic_ptr_ty],
                              [IntrNoMem, NoUndef<RetIndex>]>;

  def int_spv_unpackhalf2x16
      : DefaultAttrsIntrinsic<[llvm_anyfloat_ty], [llvm_i32_ty], [IntrNoMem]>;

  def int_spv_packhalf2x16
      : DefaultAttrsIntrinsic<[llvm_anyint_ty], [llvm_anyfloat_ty],
                              [IntrNoMem]>;
}
