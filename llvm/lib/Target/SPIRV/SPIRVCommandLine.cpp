//===--- SPIRVCommandLine.cpp ---- Command Line Options ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains definitions of classes and functions needed for
// processing, parsing, and using CLI options for the SPIR-V backend.
//
//===----------------------------------------------------------------------===//

#include "SPIRVCommandLine.h"
#include "MCTargetDesc/SPIRVBaseInfo.h"
#include "llvm/ADT/Enum.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Error.h"
#include "llvm/TargetParser/Triple.h"

#include <string>

#define DEBUG_TYPE "spirv-commandline"

using namespace llvm;

// Store entries as EnumStrings for reduced code/data size.
constexpr EnumStringDef<SPIRV::Extension::Extension> SPIRVExtensionDefs[] = {
#define ENTRY(Name) {{#Name}, SPIRV::Extension::Extension::Name},
    // clang-format off
    ENTRY(SPV_EXT_shader_atomic_float_add)
    ENTRY(SPV_EXT_shader_atomic_float16_add)
    ENTRY(SPV_EXT_shader_atomic_float_min_max)
    ENTRY(SPV_INTEL_16bit_atomics)
    ENTRY(SPV_NV_shader_atomic_fp16_vector)
    ENTRY(SPV_EXT_arithmetic_fence)
    ENTRY(SPV_EXT_demote_to_helper_invocation)
    ENTRY(SPV_EXT_descriptor_indexing)
    ENTRY(SPV_EXT_float8)
    ENTRY(SPV_EXT_fragment_fully_covered)
    ENTRY(SPV_EXT_fragment_invocation_density)
    ENTRY(SPV_EXT_fragment_shader_interlock)
    ENTRY(SPV_EXT_mesh_shader)
    ENTRY(SPV_EXT_shader_stencil_export)
    ENTRY(SPV_EXT_shader_viewport_index_layer)
    ENTRY(SPV_GOOGLE_hlsl_functionality1)
    ENTRY(SPV_GOOGLE_user_type)
    ENTRY(SPV_ALTERA_arbitrary_precision_integers)
    ENTRY(SPV_ALTERA_arbitrary_precision_floating_point)
    ENTRY(SPV_INTEL_cache_controls)
    ENTRY(SPV_INTEL_float_controls2)
    ENTRY(SPV_INTEL_global_variable_fpga_decorations)
    ENTRY(SPV_INTEL_global_variable_host_access)
    ENTRY(SPV_INTEL_optnone)
    ENTRY(SPV_EXT_optnone)
    ENTRY(SPV_INTEL_usm_storage_classes)
    ENTRY(SPV_INTEL_split_barrier)
    ENTRY(SPV_INTEL_subgroups)
    ENTRY(SPV_INTEL_media_block_io)
    ENTRY(SPV_INTEL_memory_access_aliasing)
    ENTRY(SPV_INTEL_joint_matrix)
    ENTRY(SPV_INTEL_masked_gather_scatter)
    ENTRY(SPV_KHR_16bit_storage)
    ENTRY(SPV_KHR_device_group)
    ENTRY(SPV_KHR_fragment_shading_rate)
    ENTRY(SPV_KHR_multiview)
    ENTRY(SPV_KHR_post_depth_coverage)
    ENTRY(SPV_KHR_shader_draw_parameters)
    ENTRY(SPV_KHR_ray_tracing)
    ENTRY(SPV_KHR_storage_buffer_storage_class)
    ENTRY(SPV_KHR_uniform_group_instructions)
    ENTRY(SPV_KHR_no_integer_wrap_decoration)
    ENTRY(SPV_KHR_float_controls)
    ENTRY(SPV_KHR_expect_assume)
    ENTRY(SPV_KHR_bit_instructions)
    ENTRY(SPV_KHR_integer_dot_product)
    ENTRY(SPV_KHR_linkonce_odr)
    ENTRY(SPV_KHR_fma)
    ENTRY(SPV_INTEL_inline_assembly)
    ENTRY(SPV_INTEL_bindless_images)
    ENTRY(SPV_EXT_bfloat16_arithmetic)
    ENTRY(SPV_INTEL_bfloat16_arithmetic)
    ENTRY(SPV_INTEL_bfloat16_conversion)
    ENTRY(SPV_KHR_subgroup_rotate)
    ENTRY(SPV_INTEL_variable_length_array)
    ENTRY(SPV_INTEL_function_pointers)
    ENTRY(SPV_KHR_shader_clock)
    ENTRY(SPV_KHR_cooperative_matrix)
    ENTRY(SPV_KHR_non_semantic_info)
    ENTRY(SPV_KHR_relaxed_extended_instruction)
    ENTRY(SPV_KHR_ray_query)
    ENTRY(SPV_EXT_shader_image_int64)
    ENTRY(SPV_KHR_fragment_shader_barycentric)
    ENTRY(SPV_KHR_physical_storage_buffer)
    ENTRY(SPV_KHR_vulkan_memory_model)
    ENTRY(SPV_NV_shader_subgroup_partitioned)
    ENTRY(SPV_EXT_shader_subgroup_partitioned)
    ENTRY(SPV_INTEL_long_composites)
    ENTRY(SPV_INTEL_fp_max_error)
    ENTRY(SPV_INTEL_subgroup_matrix_multiply_accumulate)
    ENTRY(SPV_INTEL_ternary_bitwise_function)
    ENTRY(SPV_INTEL_sigmoid)
    ENTRY(SPV_INTEL_2d_block_io)
    ENTRY(SPV_INTEL_int4)
    ENTRY(SPV_KHR_float_controls2)
    ENTRY(SPV_INTEL_tensor_float32_conversion)
    ENTRY(SPV_INTEL_rounded_divide_sqrt)
    ENTRY(SPV_KHR_bfloat16)
    ENTRY(SPV_EXT_relaxed_printf_string_address_space)
    ENTRY(SPV_INTEL_predicated_io)
    ENTRY(SPV_KHR_maximal_reconvergence)
    ENTRY(SPV_INTEL_kernel_attributes)
    ENTRY(SPV_ALTERA_blocking_pipes)
    ENTRY(SPV_ALTERA_arbitrary_precision_fixed_point)
    ENTRY(SPV_EXT_image_raw10_raw12)
    ENTRY(SPV_INTEL_unstructured_loop_controls)
    ENTRY(SPV_AMD_weak_linkage)
    ENTRY(SPV_KHR_abort)
    ENTRY(SPV_KHR_poison_freeze)
    ENTRY(SPV_KHR_untyped_pointers)
    ENTRY(SPV_EXT_long_vector)
    ENTRY(SPV_EXT_ocp_microscaling_types)
    ENTRY(SPV_KHR_quad_control)
    ENTRY(SPV_KHR_compute_shader_derivatives)
    ENTRY(SPV_KHR_relaxed_extended_instruction)
    ENTRY(SPV_INTEL_device_barrier)
// clang-format on
#undef ENTRY
};
static constexpr auto SPIRVExtensions = BUILD_ENUM_STRINGS(SPIRVExtensionDefs);

Error SPIRVExtensionsParser::parse(StringRef ArgValue, ExtensionSet &Enabled,
                                   ExtensionSet &Disabled) {
  SmallVector<StringRef, 10> Tokens;
  ArgValue.split(Tokens, ",", -1, false);

  ExtensionSet EnabledExtensions;

  auto M = partition(Tokens, [](auto &&T) { return T.starts_with('+'); });

  if (std::any_of(M, Tokens.end(), equal_to("all")))
    for (const auto &El : SPIRVExtensions)
      Enabled.insert(El.value());

  for (auto &&Token : make_range(Tokens.begin(), M)) {
    StringRef ExtensionName = Token.substr(1);
    const auto *Entry = EnumStrings(SPIRVExtensions).fromString(ExtensionName);
    if (!Entry)
      return createStringError("Unknown SPIR-V extension: " + Token);
    EnabledExtensions.insert(Entry->value());
  }

  for (auto &&Token : make_range(M, Tokens.end())) {
    if (Token == "all")
      continue;

    if (Token.size() == 3 && Token.upper() == "KHR") {
      for (const auto &E : SPIRVExtensions)
        if (StringRef(E.name()).starts_with("SPV_KHR_"))
          Enabled.insert(E.value());
      continue;
    }

    if (Token.empty() || (!Token.starts_with("+") && !Token.starts_with("-")))
      return createStringError("Invalid extension list format: " + Token);

    const auto *Entry =
        EnumStrings(SPIRVExtensions).fromString(Token.substr(1));
    if (!Entry)
      return createStringError("Unknown SPIR-V extension: " + Token);
    if (EnabledExtensions.count(Entry->value()))
      return createStringError(
          "Extension cannot be allowed and disallowed at the same time: " +
          Entry->name());
    Disabled.insert(Entry->value());
    Enabled.erase(Entry->value());
  }

  Enabled.insert(EnabledExtensions.begin(), EnabledExtensions.end());

  return Error::success();
}

StringRef
SPIRVExtensionsParser::checkExtensions(ArrayRef<std::string> ExtNames,
                                       ExtensionSet &AllowedExtensions) {
  for (const auto &Ext : ExtNames) {
    if (Ext == "all") {
      for (const auto &E : SPIRVExtensions)
        AllowedExtensions.insert(E.value());
      return StringRef();
    }
    const auto *Entry = EnumStrings(SPIRVExtensions).fromString(Ext);
    if (!Entry)
      return Ext;
    AllowedExtensions.insert(Entry->value());
  }
  return StringRef();
}

ExtensionSet
SPIRVExtensionsParser::getValidExtensions(const Triple &TT,
                                          const ExtensionSet &Disabled) {
  ExtensionSet R;
  SPIRV::Environment::Environment CurrentEnvironment =
      SPIRV::Environment::Environment::EnvOpenCL;
  if (TT.getOS() == Triple::Vulkan)
    CurrentEnvironment = SPIRV::Environment::Environment::EnvVulkan;

  for (const auto &E : SPIRVExtensions) {
    EnvironmentList AllowedEnv = getSymbolicOperandAllowedEnvironments(
        SPIRV::OperandCategory::OperandCategory::ExtensionOperand, E.value());

    if (llvm::is_contained(AllowedEnv, CurrentEnvironment) &&
        !Disabled.contains(E.value()))
      R.insert(E.value());
  }

  return R;
}
