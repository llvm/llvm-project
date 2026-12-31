//===- SPIRVSymbolicOperands.td ----------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines symbolic/named operands for various SPIR-V instructions.
//
//===----------------------------------------------------------------------===//

include "llvm/TableGen/SearchableTable.td"

//===----------------------------------------------------------------------===//
// Lookup table containing symbolic operands with the following columns:
// - Category (Extension/Capability/BuiltIn/etc.)
// - Value (32-bit representation for binary emission)
// - Mnemonic (String representation for textual emission)
// - MinVersion
// - MaxVersion
//===----------------------------------------------------------------------===//

// Forward-declare classes used in SymbolicOperand
class OperandCategory;

class SymbolicOperand<OperandCategory category, bits<32> value, string mnemonic, bits<32> minVersion, bits<32> maxVersion> {
  OperandCategory Category = category;
  bits<32> Value = value;
  string Mnemonic = mnemonic;
  bits<32> MinVersion = minVersion;
  bits<32> MaxVersion = maxVersion;
}

def SymbolicOperands : GenericTable {
  let FilterClass = "SymbolicOperand";
  let Fields = ["Category", "Value", "Mnemonic", "MinVersion", "MaxVersion"];
  string TypeOf_Category = "OperandCategory";
  let PrimaryKey = ["Category", "Value"];
  // Function for looking up symbolic operands based on category and value.
  let PrimaryKeyName = "lookupSymbolicOperandByCategoryAndValue";
}

// Function for looking up symbolic operands based on just category.
def lookupSymbolicOperandByCategory : SearchIndex {
  let Table = SymbolicOperands;
  let Key = ["Category"];
}

// Function for looking up symbolic operands based on category and mnemonic.
def lookupSymbolicOperandByCategoryAndMnemonic : SearchIndex {
  let Table = SymbolicOperands;
  let Key = ["Category", "Mnemonic"];
}

//===----------------------------------------------------------------------===//
// Lookup table for matching symbolic operands (category + 32-bit value) to
// a SPIR-V extension.
//===----------------------------------------------------------------------===//

// Forward-declare classes used in ExtensionEntry
class Extension;

class ExtensionEntry<OperandCategory category, bits<32> value, Extension reqExtension> {
  OperandCategory Category = category;
  bits<32> Value = value;
  Extension ReqExtension = reqExtension;
}

def ExtensionEntries : GenericTable {
  let FilterClass = "ExtensionEntry";
  let Fields = ["Category", "Value", "ReqExtension"];
  string TypeOf_Category = "OperandCategory";
  string TypeOf_ReqExtension = "Extension";
  let PrimaryKey = ["Category", "Value"];
  // Function for looking up the extension by category + value.
  let PrimaryKeyName = "lookupExtensionByCategoryAndValue";
}

// Function to lookup symbolic operands enabled by a given extension.
def lookupSymbolicOperandsEnabledByExtension : SearchIndex {
  let Table = ExtensionEntries;
  let Key = ["ReqExtension", "Category"];
}

//===----------------------------------------------------------------------===//
// Lookup table for matching symbolic operands (category + 32-bit value) to
// SPIR-V capabilities. If an operand requires more than one capability, there
// will be multiple consecutive entries present in the table.
//===----------------------------------------------------------------------===//

// Forward-declare classes used in ExtensionEntry
class Capability;

class CapabilityEntry<OperandCategory category, bits<32> value, Capability reqCabaility> {
  OperandCategory Category = category;
  bits<32> Value = value;
  Capability ReqCapability = reqCabaility;
}

def CapabilityEntries : GenericTable {
  let FilterClass = "CapabilityEntry";
  let Fields = ["Category", "Value", "ReqCapability"];
  string TypeOf_Category = "OperandCategory";
  string TypeOf_ReqCapability = "Capability";
  let PrimaryKey = ["Category", "Value"];
  // Function for looking up a (the first) capability by category + value. Next
  // capabilities should be consecutive.
  let PrimaryKeyName = "lookupCapabilityByCategoryAndValue";
}

//===----------------------------------------------------------------------===//
// Lookup table for matching symbolic operands (category + 32-bit value) to
// SPIR-V environments. If an operand is allows in more than one environment,
// there will be multiple consecutive entries present in the table.
//===----------------------------------------------------------------------===//

// Forward-declare classes used in ExtensionEntry
class Environment;

class EnvironmentEntry<OperandCategory category, bits<32> value,
                       Environment allowedEnvironment> {
  OperandCategory Category = category;
  bits<32> Value = value;
  Environment AllowedEnvironment = allowedEnvironment;
}

def EnvironmentEntries : GenericTable {
  let FilterClass = "EnvironmentEntry";
  let Fields = ["Category", "Value", "AllowedEnvironment"];
  string TypeOf_Category = "OperandCategory";
  string TypeOf_AllowedEnvironment = "Environment";
  let PrimaryKey = ["Category", "Value"];
  // Function for looking up a (the first) environment by category + value. Next
  // environment should be consecutive.
  let PrimaryKeyName = "lookupEnvironmentByCategoryAndValue";
}

//===----------------------------------------------------------------------===//
// Multiclass used to define a SymbolicOperand and at the same time declare
// required extension and capabilities.
//===----------------------------------------------------------------------===//

multiclass SymbolicOperandWithRequirements<
    OperandCategory category, bits<32> value, string mnemonic,
    bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions,
    list<Capability> reqCapabilities, list<Environment> allowedEnvironments> {
  assert !ge(!size(mnemonic), 1), "No mnemonic/string representation provided "
                                  "for symbolic operand with value "#value;
  def : SymbolicOperand<category, value, mnemonic, minVersion, maxVersion>;

  assert !le(!size(reqExtensions), 1),
      "Too many required extensions for a symbolic/named operand: "#mnemonic;
  if !eq(!size(reqExtensions), 1) then {
    def : ExtensionEntry<category, value, reqExtensions[0]>;
  }

  foreach capability = reqCapabilities in {
    def : CapabilityEntry<category, value, capability>;
  }

  foreach environment = allowedEnvironments in {
    def : EnvironmentEntry<category, value, environment>;
  }
}

//===----------------------------------------------------------------------===//
// Enum defining different categories of symbolic/named operands.
//===----------------------------------------------------------------------===//

def OperandCategory : GenericEnum {
  let FilterClass = "OperandCategory";
}

class OperandCategory;

def ExtensionOperand : OperandCategory;
def CapabilityOperand : OperandCategory;
def SourceLanguageOperand : OperandCategory;
def AddressingModelOperand : OperandCategory;
def ExecutionModelOperand : OperandCategory;
def MemoryModelOperand : OperandCategory;
def ExecutionModeOperand : OperandCategory;
def StorageClassOperand : OperandCategory;
def DimOperand : OperandCategory;
def SamplerAddressingModeOperand : OperandCategory;
def SamplerFilterModeOperand : OperandCategory;
def ImageFormatOperand : OperandCategory;
def ImageChannelOrderOperand : OperandCategory;
def ImageChannelDataTypeOperand : OperandCategory;
def ImageOperandOperand : OperandCategory;
def FPFastMathModeOperand : OperandCategory;
def FPRoundingModeOperand : OperandCategory;
def LinkageTypeOperand : OperandCategory;
def AccessQualifierOperand : OperandCategory;
def FunctionParameterAttributeOperand : OperandCategory;
def DecorationOperand : OperandCategory;
def BuiltInOperand : OperandCategory;
def SelectionControlOperand : OperandCategory;
def LoopControlOperand : OperandCategory;
def FunctionControlOperand : OperandCategory;
def MemorySemanticsOperand : OperandCategory;
def MemoryOperandOperand : OperandCategory;
def ScopeOperand : OperandCategory;
def GroupOperationOperand : OperandCategory;
def KernelEnqueueFlagsOperand : OperandCategory;
def KernelProfilingInfoOperand : OperandCategory;
def OpcodeOperand : OperandCategory;
def CooperativeMatrixLayoutOperand : OperandCategory;
def CooperativeMatrixOperandsOperand : OperandCategory;
def SpecConstantOpOperandsOperand : OperandCategory;
def MatrixMultiplyAccumulateOperandsOperand : OperandCategory;
def FPEncodingOperand : OperandCategory;
def PackedVectorFormatsOperand : OperandCategory;

//===----------------------------------------------------------------------===//
// Definition of the Environments
//===----------------------------------------------------------------------===//

def Environment : GenericEnum, Operand<i32> {
  let FilterClass = "Environment";
  let ValueField = "Value";
}

class Environment<bits<32> value> { bits<32> Value = value; }

def EnvOpenCL : Environment<0>;
def EnvVulkan : Environment<1>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Extension enum values and at the same time
// SymbolicOperand entries.
//===----------------------------------------------------------------------===//

def Extension : GenericEnum, Operand<i32> {
  let FilterClass = "Extension";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = "printExtension";
  let UnderlyingType = "uint32_t";
}

class Extension<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ExtensionOperand<bits<32> value,
                            list<Environment> allowedEnvironments> {
  def NAME : Extension<NAME, value>;
  defm : SymbolicOperandWithRequirements<ExtensionOperand, value, NAME, 0,
                                         0, [], [], allowedEnvironments>;
}

defm SPV_AMD_shader_explicit_vertex_parameter
    : ExtensionOperand<1, [EnvVulkan]>;
defm SPV_AMD_shader_trinary_minmax_extension : ExtensionOperand<2, [EnvVulkan]>;
defm SPV_AMD_gcn_shader : ExtensionOperand<3, [EnvVulkan]>;
defm SPV_KHR_shader_ballot : ExtensionOperand<4, [EnvVulkan]>;
defm SPV_AMD_shader_ballot : ExtensionOperand<5, [EnvVulkan]>;
defm SPV_AMD_gpu_shader_half_float : ExtensionOperand<6, [EnvVulkan]>;
defm SPV_KHR_shader_draw_parameters : ExtensionOperand<7, [EnvVulkan]>;
defm SPV_KHR_subgroup_vote : ExtensionOperand<8, [EnvVulkan]>;
defm SPV_KHR_16bit_storage : ExtensionOperand<9, [EnvVulkan]>;
defm SPV_KHR_device_group : ExtensionOperand<10, [EnvVulkan]>;
defm SPV_KHR_multiview : ExtensionOperand<11, [EnvVulkan]>;
defm SPV_NVX_multiview_per_view_attributes : ExtensionOperand<12, [EnvVulkan]>;
defm SPV_NV_viewport_array2 : ExtensionOperand<13, [EnvVulkan]>;
defm SPV_NV_stereo_view_rendering : ExtensionOperand<14, [EnvVulkan]>;
defm SPV_NV_sample_mask_override_coverage : ExtensionOperand<15, [EnvVulkan]>;
defm SPV_NV_geometry_shader_passthrough : ExtensionOperand<16, [EnvVulkan]>;
defm SPV_AMD_texture_gather_bias_lod : ExtensionOperand<17, [EnvVulkan]>;
defm SPV_KHR_storage_buffer_storage_class : ExtensionOperand<18, [EnvVulkan]>;
defm SPV_KHR_variable_pointers : ExtensionOperand<19, [EnvVulkan]>;
defm SPV_AMD_gpu_shader_int16 : ExtensionOperand<20, [EnvVulkan]>;
defm SPV_KHR_post_depth_coverage : ExtensionOperand<21, [EnvVulkan]>;
defm SPV_KHR_shader_atomic_counter_ops : ExtensionOperand<22, []>;
defm SPV_EXT_shader_stencil_export : ExtensionOperand<23, [EnvVulkan]>;
defm SPV_EXT_shader_viewport_index_layer : ExtensionOperand<24, [EnvVulkan]>;
defm SPV_AMD_shader_image_load_store_lod : ExtensionOperand<25, [EnvVulkan]>;
defm SPV_AMD_shader_fragment_mask : ExtensionOperand<26, [EnvVulkan]>;
defm SPV_EXT_fragment_fully_covered : ExtensionOperand<27, [EnvVulkan]>;
defm SPV_AMD_gpu_shader_half_float_fetch : ExtensionOperand<28, [EnvVulkan]>;
defm SPV_GOOGLE_decorate_string : ExtensionOperand<29, [EnvVulkan]>;
defm SPV_GOOGLE_hlsl_functionality1 : ExtensionOperand<30, [EnvVulkan]>;
defm SPV_NV_shader_subgroup_partitioned : ExtensionOperand<31, [EnvVulkan]>;
defm SPV_EXT_descriptor_indexing : ExtensionOperand<32, [EnvVulkan]>;
defm SPV_KHR_8bit_storage : ExtensionOperand<33, [EnvVulkan]>;
defm SPV_KHR_vulkan_memory_model : ExtensionOperand<34, [EnvVulkan]>;
defm SPV_NV_ray_tracing : ExtensionOperand<35, [EnvVulkan]>;
defm SPV_NV_compute_shader_derivatives : ExtensionOperand<36, [EnvVulkan]>;
defm SPV_NV_fragment_shader_barycentric : ExtensionOperand<37, [EnvVulkan]>;
defm SPV_NV_mesh_shader : ExtensionOperand<38, [EnvVulkan]>;
defm SPV_NV_shader_image_footprint : ExtensionOperand<39, [EnvVulkan]>;
defm SPV_NV_shading_rate : ExtensionOperand<40, [EnvVulkan]>;
defm SPV_INTEL_subgroups : ExtensionOperand<41, [EnvOpenCL]>;
defm SPV_INTEL_media_block_io : ExtensionOperand<42, [EnvOpenCL]>;
defm SPV_EXT_fragment_invocation_density : ExtensionOperand<44, [EnvVulkan]>;
defm SPV_KHR_no_integer_wrap_decoration : ExtensionOperand<45, [EnvOpenCL]>;
defm SPV_KHR_float_controls : ExtensionOperand<46, [EnvVulkan, EnvOpenCL]>;
defm SPV_EXT_physical_storage_buffer : ExtensionOperand<47, [EnvVulkan]>;
defm SPV_INTEL_fpga_memory_attributes : ExtensionOperand<48, [EnvOpenCL]>;
defm SPV_NV_cooperative_matrix : ExtensionOperand<49, [EnvVulkan]>;
defm SPV_INTEL_shader_integer_functions2
    : ExtensionOperand<50, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_fpga_loop_controls : ExtensionOperand<51, [EnvOpenCL]>;
defm SPV_EXT_fragment_shader_interlock : ExtensionOperand<52, [EnvVulkan]>;
defm SPV_NV_shader_sm_builtins : ExtensionOperand<53, [EnvVulkan]>;
defm SPV_KHR_shader_clock : ExtensionOperand<54, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_unstructured_loop_controls : ExtensionOperand<55, [EnvOpenCL]>;
defm SPV_EXT_demote_to_helper_invocation : ExtensionOperand<56, [EnvVulkan]>;
defm SPV_INTEL_fpga_reg : ExtensionOperand<57, [EnvOpenCL]>;
defm SPV_ALTERA_blocking_pipes : ExtensionOperand<58, [EnvOpenCL]>;
defm SPV_GOOGLE_user_type : ExtensionOperand<59, [EnvVulkan]>;
defm SPV_KHR_physical_storage_buffer : ExtensionOperand<60, [EnvVulkan]>;
defm SPV_INTEL_kernel_attributes : ExtensionOperand<61, [EnvOpenCL]>;
defm SPV_KHR_non_semantic_info : ExtensionOperand<62, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_io_pipes : ExtensionOperand<63, [EnvOpenCL]>;
defm SPV_KHR_ray_tracing : ExtensionOperand<64, [EnvVulkan]>;
defm SPV_KHR_ray_query : ExtensionOperand<65, [EnvVulkan]>;
defm SPV_INTEL_fpga_memory_accesses : ExtensionOperand<66, [EnvOpenCL]>;
defm SPV_ALTERA_arbitrary_precision_integers : ExtensionOperand<67, [EnvOpenCL]>;
defm SPV_EXT_shader_atomic_float_add
    : ExtensionOperand<68, [EnvVulkan, EnvOpenCL]>;
defm SPV_KHR_terminate_invocation : ExtensionOperand<69, [EnvVulkan]>;
defm SPV_KHR_fragment_shading_rate : ExtensionOperand<70, [EnvVulkan]>;
defm SPV_EXT_shader_image_int64 : ExtensionOperand<71, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_fp_fast_math_mode : ExtensionOperand<72, [EnvOpenCL]>;
defm SPV_INTEL_fpga_cluster_attributes : ExtensionOperand<73, [EnvOpenCL]>;
defm SPV_INTEL_loop_fuse : ExtensionOperand<74, [EnvOpenCL]>;
defm SPV_EXT_shader_atomic_float_min_max
    : ExtensionOperand<75, [EnvVulkan, EnvOpenCL]>;
defm SPV_KHR_workgroup_memory_explicit_layout
    : ExtensionOperand<76, [EnvVulkan]>;
defm SPV_KHR_linkonce_odr : ExtensionOperand<77, [EnvOpenCL]>;
defm SPV_KHR_expect_assume : ExtensionOperand<78, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_fpga_dsp_control : ExtensionOperand<79, [EnvOpenCL]>;
defm SPV_NV_bindless_texture : ExtensionOperand<80, [EnvVulkan]>;
defm SPV_INTEL_fpga_invocation_pipelining_attributes
    : ExtensionOperand<81, [EnvOpenCL]>;
defm SPV_KHR_subgroup_uniform_control_flow : ExtensionOperand<82, [EnvVulkan]>;
defm SPV_HUAWEI_subpass_shading : ExtensionOperand<83, [EnvVulkan]>;
defm SPV_KHR_integer_dot_product : ExtensionOperand<84, [EnvVulkan, EnvOpenCL]>;
defm SPV_EXT_shader_atomic_float16_add
    : ExtensionOperand<85, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_runtime_aligned : ExtensionOperand<86, [EnvOpenCL]>;
defm SPV_KHR_bit_instructions : ExtensionOperand<87, [EnvOpenCL]>;
defm SPV_NV_ray_tracing_motion_blur : ExtensionOperand<88, [EnvVulkan]>;
defm SPV_KHR_uniform_group_instructions : ExtensionOperand<89, [EnvOpenCL]>;
defm SPV_KHR_subgroup_rotate : ExtensionOperand<90, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_split_barrier : ExtensionOperand<91, [EnvOpenCL]>;
defm SPV_KHR_ray_cull_mask : ExtensionOperand<92, [EnvVulkan]>;
defm SPV_KHR_fragment_shader_barycentric : ExtensionOperand<93, [EnvVulkan]>;
defm SPV_EXT_relaxed_printf_string_address_space
    : ExtensionOperand<94, [EnvOpenCL]>;
defm SPV_EXT_mesh_shader : ExtensionOperand<96, [EnvVulkan]>;
defm SPV_ARM_core_builtins : ExtensionOperand<97, [EnvVulkan]>;
defm SPV_EXT_opacity_micromap : ExtensionOperand<98, [EnvVulkan]>;
defm SPV_NV_shader_invocation_reorder : ExtensionOperand<99, [EnvVulkan]>;
defm SPV_INTEL_usm_storage_classes : ExtensionOperand<100, [EnvOpenCL]>;
defm SPV_INTEL_fpga_latency_control : ExtensionOperand<101, [EnvOpenCL]>;
defm SPV_INTEL_fpga_argument_interfaces : ExtensionOperand<102, [EnvOpenCL]>;
defm SPV_INTEL_optnone : ExtensionOperand<103, [EnvOpenCL]>;
defm SPV_INTEL_function_pointers : ExtensionOperand<104, [EnvOpenCL]>;
defm SPV_INTEL_variable_length_array : ExtensionOperand<105, [EnvOpenCL]>;
defm SPV_INTEL_bfloat16_conversion : ExtensionOperand<106, [EnvOpenCL]>;
defm SPV_INTEL_inline_assembly : ExtensionOperand<107, [EnvOpenCL]>;
defm SPV_INTEL_cache_controls : ExtensionOperand<108, [EnvOpenCL]>;
defm SPV_INTEL_global_variable_host_access : ExtensionOperand<109, [EnvOpenCL]>;
defm SPV_INTEL_global_variable_fpga_decorations
    : ExtensionOperand<110, [EnvOpenCL]>;
defm SPV_KHR_cooperative_matrix : ExtensionOperand<111, [EnvVulkan, EnvOpenCL]>;
defm SPV_EXT_arithmetic_fence : ExtensionOperand<112, [EnvOpenCL]>;
defm SPV_EXT_optnone : ExtensionOperand<113, [EnvOpenCL]>;
defm SPV_INTEL_joint_matrix : ExtensionOperand<114, [EnvOpenCL]>;
defm SPV_INTEL_float_controls2 : ExtensionOperand<115, [EnvOpenCL]>;
defm SPV_INTEL_bindless_images : ExtensionOperand<116, [EnvOpenCL]>;
defm SPV_INTEL_long_composites : ExtensionOperand<117, [EnvOpenCL]>;
defm SPV_INTEL_memory_access_aliasing : ExtensionOperand<118, [EnvOpenCL]>;
defm SPV_INTEL_fp_max_error : ExtensionOperand<119, [EnvOpenCL]>;
defm SPV_INTEL_ternary_bitwise_function : ExtensionOperand<120, [EnvOpenCL]>;
defm SPV_INTEL_subgroup_matrix_multiply_accumulate
    : ExtensionOperand<121, [EnvOpenCL]>;
defm SPV_INTEL_2d_block_io : ExtensionOperand<122, [EnvOpenCL]>;
defm SPV_INTEL_int4 : ExtensionOperand<123, [EnvOpenCL]>;
defm SPV_KHR_float_controls2 : ExtensionOperand<124, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_tensor_float32_conversion : ExtensionOperand<125, [EnvOpenCL]>;
defm SPV_KHR_bfloat16 : ExtensionOperand<126, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_predicated_io : ExtensionOperand<127, [EnvOpenCL]>;
defm SPV_KHR_maximal_reconvergence : ExtensionOperand<128, [EnvVulkan]>;
defm SPV_EXT_bfloat16_arithmetic
    : ExtensionOperand<129, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_16bit_atomics : ExtensionOperand<130, [EnvVulkan, EnvOpenCL]>;
defm SPV_ALTERA_arbitrary_precision_fixed_point : ExtensionOperand<131, [EnvOpenCL, EnvVulkan]>;
defm SPV_NV_shader_atomic_fp16_vector
    : ExtensionOperand<132, [EnvVulkan, EnvOpenCL]>;
defm SPV_EXT_image_raw10_raw12 :ExtensionOperand<133, [EnvOpenCL, EnvVulkan]>;
defm SPV_ALTERA_arbitrary_precision_floating_point: ExtensionOperand<134, [EnvOpenCL]>;
defm SPV_KHR_fma : ExtensionOperand<135, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_masked_gather_scatter : ExtensionOperand<136, [EnvOpenCL]>;
defm SPV_AMD_weak_linkage : ExtensionOperand<137, [EnvOpenCL]>;
// SPV_KHR_abort is currently only supported in the OpenCL environment.
// Vulkan/Shader support requires emitting explicit layout decorations on the
// Message Type, which is not yet implemented.
defm SPV_KHR_abort : ExtensionOperand<138, [EnvOpenCL]>;
// SPV_KHR_poison_freeze is limited to OpenCL until a Vulkan extension enables
// it. The SPIR-V Environment appendix of the Vulkan specification does not list
// it, so VUID-VkShaderModuleCreateInfo-pCode-08741 forbids declaring it.
defm SPV_KHR_poison_freeze : ExtensionOperand<139, [EnvOpenCL]>;
defm SPV_KHR_untyped_pointers : ExtensionOperand<140, [EnvOpenCL]>;
defm SPV_EXT_long_vector : ExtensionOperand<141, [EnvOpenCL, EnvVulkan]>;
defm SPV_KHR_relaxed_extended_instruction : ExtensionOperand<142, [EnvVulkan, EnvOpenCL]>;
defm SPV_EXT_shader_subgroup_partitioned : ExtensionOperand<143, [EnvVulkan]>;
defm SPV_KHR_quad_control : ExtensionOperand<144, [EnvVulkan]>;
defm SPV_KHR_compute_shader_derivatives : ExtensionOperand<145, [EnvVulkan]>;
// Legacy name for SPV_EXT_bfloat16_arithmetic. It is kept for consumers
// that recognize only the INTEL name, until they transition to the EXT name.
defm SPV_INTEL_bfloat16_arithmetic : ExtensionOperand<146, [EnvOpenCL]>;
defm SPV_INTEL_device_barrier : ExtensionOperand<147, [EnvOpenCL]>;
// TODO: add support for shader env as well
defm SPV_INTEL_rounded_divide_sqrt : ExtensionOperand<148, [EnvOpenCL]>;
defm SPV_INTEL_sigmoid : ExtensionOperand<149, [EnvOpenCL]>;
defm SPV_EXT_float8 : ExtensionOperand<150, [EnvVulkan, EnvOpenCL]>;
defm SPV_INTEL_maximum_registers : ExtensionOperand<151, [EnvOpenCL]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Capabilities enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions, and
// capabilities.
//===----------------------------------------------------------------------===//

def Capability : GenericEnum, Operand<i32> {
  let FilterClass = "Capability";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class Capability<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass CapabilityOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def NAME : Capability<NAME, value>;
  defm : SymbolicOperandWithRequirements<CapabilityOperand, value, NAME,
                                         minVersion, maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm Matrix : CapabilityOperand<0, 0, 0, [], []>;
defm Shader : CapabilityOperand<1, 0, 0, [], [Matrix]>;
defm Geometry : CapabilityOperand<2, 0, 0, [], [Shader]>;
defm Tessellation : CapabilityOperand<3, 0, 0, [], [Shader]>;
defm Addresses : CapabilityOperand<4, 0, 0, [], []>;
defm Linkage : CapabilityOperand<5, 0, 0, [], []>;
defm Kernel : CapabilityOperand<6, 0, 0, [], []>;
defm Vector16 : CapabilityOperand<7, 0, 0, [], [Kernel]>;
defm Float16Buffer : CapabilityOperand<8, 0, 0, [], [Kernel]>;
defm Float16 : CapabilityOperand<9, 0, 0, [], []>;
defm Float64 : CapabilityOperand<10, 0, 0, [], []>;
defm Int64 : CapabilityOperand<11, 0, 0, [], []>;
defm Int64Atomics : CapabilityOperand<12, 0, 0, [], [Int64]>;
defm ImageBasic : CapabilityOperand<13, 0, 0, [], [Kernel]>;
defm ImageReadWrite : CapabilityOperand<14, 0, 0, [], [ImageBasic]>;
defm ImageMipmap : CapabilityOperand<15, 0, 0, [], [ImageBasic]>;
defm Pipes : CapabilityOperand<17, 0, 0, [], [Kernel]>;
defm Groups : CapabilityOperand<18, 0, 0, [], []>;
defm DeviceEnqueue : CapabilityOperand<19, 0, 0, [], []>;
defm LiteralSampler : CapabilityOperand<20, 0, 0, [], [Kernel]>;
defm AtomicStorage : CapabilityOperand<21, 0, 0, [], [Shader]>;
defm Int16 : CapabilityOperand<22, 0, 0, [], []>;
defm TessellationPointSize : CapabilityOperand<23, 0, 0, [], [Tessellation]>;
defm GeometryPointSize : CapabilityOperand<24, 0, 0, [], [Geometry]>;
defm ImageGatherExtended : CapabilityOperand<25, 0, 0, [], [Shader]>;
defm StorageImageMultisample : CapabilityOperand<27, 0, 0, [], [Shader]>;
defm UniformBufferArrayDynamicIndexing : CapabilityOperand<28, 0, 0, [], [Shader]>;
defm SampledImageArrayDynamicIndexing : CapabilityOperand<29, 0, 0, [], [Shader]>;
defm StorageBufferArrayDynamicIndexing : CapabilityOperand<30, 0, 0, [], [Shader]>;
defm StorageImageArrayDynamicIndexing : CapabilityOperand<31, 0, 0, [], [Shader]>;
defm ClipDistance : CapabilityOperand<32, 0, 0, [], [Shader]>;
defm CullDistance : CapabilityOperand<33, 0, 0, [], [Shader]>;
defm SampleRateShading : CapabilityOperand<35, 0, 0, [], [Shader]>;
defm SampledRect : CapabilityOperand<37, 0, 0, [], [Shader]>;
defm ImageRect : CapabilityOperand<36, 0, 0, [], [SampledRect]>;
defm GenericPointer : CapabilityOperand<38, 0, 0, [], [Addresses]>;
defm Int8 : CapabilityOperand<39, 0, 0, [], []>;
defm InputAttachment : CapabilityOperand<40, 0, 0, [], [Shader]>;
defm SparseResidency : CapabilityOperand<41, 0, 0, [], [Shader]>;
defm MinLod : CapabilityOperand<42, 0, 0, [], [Shader]>;
defm Sampled1D : CapabilityOperand<43, 0, 0, [], []>;
defm Image1D : CapabilityOperand<44, 0, 0, [], [Sampled1D]>;
defm SampledCubeArray : CapabilityOperand<45, 0, 0, [], [Shader]>;
defm ImageCubeArray : CapabilityOperand<34, 0, 0, [], [SampledCubeArray]>;
defm SampledBuffer : CapabilityOperand<46, 0, 0, [], []>;
defm ImageBuffer : CapabilityOperand<47, 0, 0, [], [SampledBuffer]>;
defm ImageMSArray : CapabilityOperand<48, 0, 0, [], [Shader]>;
defm StorageImageExtendedFormats : CapabilityOperand<49, 0, 0, [], [Shader]>;
defm ImageQuery : CapabilityOperand<50, 0, 0, [], [Shader]>;
defm DerivativeControl : CapabilityOperand<51, 0, 0, [], [Shader]>;
defm InterpolationFunction : CapabilityOperand<52, 0, 0, [], [Shader]>;
defm TransformFeedback : CapabilityOperand<53, 0, 0, [], [Shader]>;
defm GeometryStreams : CapabilityOperand<54, 0, 0, [], [Geometry]>;
defm StorageImageReadWithoutFormat : CapabilityOperand<55, 0, 0, [], [Shader]>;
defm StorageImageWriteWithoutFormat : CapabilityOperand<56, 0, 0, [], [Shader]>;
defm MultiViewport : CapabilityOperand<57, 0, 0, [], [Geometry]>;
defm SubgroupDispatch : CapabilityOperand<58, 0x10100, 0, [], [DeviceEnqueue]>;
defm NamedBarrier : CapabilityOperand<59, 0x10100, 0, [], [Kernel]>;
defm PipeStorage : CapabilityOperand<60, 0x10100, 0, [], [Pipes]>;
defm GroupNonUniform : CapabilityOperand<61, 0x10300, 0, [], []>;
defm GroupNonUniformVote : CapabilityOperand<62, 0x10300, 0, [], [GroupNonUniform]>;
defm GroupNonUniformArithmetic : CapabilityOperand<63, 0x10300, 0, [], [GroupNonUniform]>;
defm GroupNonUniformBallot : CapabilityOperand<64, 0x10300, 0, [], [GroupNonUniform]>;
defm GroupNonUniformShuffle : CapabilityOperand<65, 0x10300, 0, [], [GroupNonUniform]>;
defm GroupNonUniformShuffleRelative : CapabilityOperand<66, 0x10300, 0, [], [GroupNonUniform]>;
defm GroupNonUniformClustered : CapabilityOperand<67, 0x10300, 0, [], [GroupNonUniform]>;
defm GroupNonUniformQuad : CapabilityOperand<68, 0x10300, 0, [], [GroupNonUniform]>;
defm ShaderLayer : CapabilityOperand<69, 0x10500, 0, [], []>;
defm FragmentShadingRateKHR : CapabilityOperand<4422, 0, 0, [SPV_KHR_fragment_shading_rate], [Shader]>;
defm SubgroupBallotKHR : CapabilityOperand<4423, 0, 0, [SPV_KHR_shader_ballot], []>;
defm DrawParameters : CapabilityOperand<4427, 0x10300, 0, [SPV_KHR_shader_draw_parameters], [Shader]>;
defm SubgroupVoteKHR : CapabilityOperand<4431, 0, 0, [SPV_KHR_subgroup_vote], []>;
defm StorageBuffer16BitAccess : CapabilityOperand<4433, 0x10300, 0, [SPV_KHR_16bit_storage], []>;
defm StorageUniform16 : CapabilityOperand<4434, 0x10300, 0, [SPV_KHR_16bit_storage], [StorageBuffer16BitAccess]>;
defm StoragePushConstant16 : CapabilityOperand<4435, 0x10300, 0, [SPV_KHR_16bit_storage], []>;
defm StorageInputOutput16 : CapabilityOperand<4436, 0x10300, 0, [SPV_KHR_16bit_storage], []>;
defm DeviceGroup : CapabilityOperand<4437, 0x10300, 0, [SPV_KHR_device_group], []>;
defm MultiView : CapabilityOperand<4439, 0x10300, 0, [SPV_KHR_multiview], [Shader]>;
defm VariablePointersStorageBuffer : CapabilityOperand<4441, 0x10300, 0, [SPV_KHR_variable_pointers], [Shader]>;
defm VariablePointers : CapabilityOperand<4442, 0x10300, 0, [SPV_KHR_variable_pointers], [VariablePointersStorageBuffer]>;
defm AtomicStorageOps : CapabilityOperand<4445, 0, 0, [SPV_KHR_shader_atomic_counter_ops], []>;
defm SampleMaskPostDepthCoverage : CapabilityOperand<4447, 0, 0, [SPV_KHR_post_depth_coverage], []>;
defm StorageBuffer8BitAccess : CapabilityOperand<4448, 0, 0, [SPV_KHR_8bit_storage], []>;
defm UniformAndStorageBuffer8BitAccess : CapabilityOperand<4449, 0, 0, [SPV_KHR_8bit_storage], [StorageBuffer8BitAccess]>;
defm StoragePushConstant8 : CapabilityOperand<4450, 0, 0, [SPV_KHR_8bit_storage], []>;
defm DenormPreserve : CapabilityOperand<4464, 0x10400, 0, [SPV_KHR_float_controls], []>;
defm DenormFlushToZero : CapabilityOperand<4465, 0x10400, 0, [SPV_KHR_float_controls], []>;
defm SignedZeroInfNanPreserve : CapabilityOperand<4466, 0x10400, 0, [SPV_KHR_float_controls], []>;
defm RoundingModeRTE : CapabilityOperand<4467, 0x10400, 0, [SPV_KHR_float_controls], []>;
defm RoundingModeRTZ : CapabilityOperand<4468, 0x10400, 0, [SPV_KHR_float_controls], []>;
defm Float16ImageAMD : CapabilityOperand<5008, 0, 0, [], [Shader]>;
defm ImageGatherBiasLodAMD : CapabilityOperand<5009, 0, 0, [], [Shader]>;
defm FragmentMaskAMD : CapabilityOperand<5010, 0, 0, [], [Shader]>;
defm StencilExportEXT : CapabilityOperand<5013, 0, 0, [SPV_EXT_shader_stencil_export], [Shader]>;
defm ImageReadWriteLodAMD : CapabilityOperand<5015, 0, 0, [], [Shader]>;
defm Int64ImageEXT : CapabilityOperand<5016, 0, 0, [SPV_EXT_shader_image_int64], [Int64]>;
defm ShaderClockKHR : CapabilityOperand<5055, 0, 0, [SPV_KHR_shader_clock], []>;
defm BFloat16TypeKHR : CapabilityOperand<5116, 0, 0, [SPV_KHR_bfloat16], []>;
defm SampleMaskOverrideCoverageNV : CapabilityOperand<5249, 0, 0, [], [SampleRateShading]>;
defm GeometryShaderPassthroughNV : CapabilityOperand<5251, 0, 0, [], [Geometry]>;
defm ShaderViewportIndexLayerEXT : CapabilityOperand<5254, 0, 0, [SPV_EXT_shader_viewport_index_layer], [MultiViewport]>;
defm ShaderViewportMaskNV : CapabilityOperand<5255, 0, 0, [], [ShaderViewportIndexLayerEXT]>;
defm ShaderStereoViewNV : CapabilityOperand<5259, 0, 0, [], [ShaderViewportMaskNV]>;
defm PerViewAttributesNV : CapabilityOperand<5260, 0, 0, [], [MultiView]>;
defm FragmentFullyCoveredEXT : CapabilityOperand<5265, 0, 0, [SPV_EXT_fragment_fully_covered], [Shader]>;
defm MeshShadingNV : CapabilityOperand<5266, 0, 0, [], [Shader]>;
defm ShaderNonUniformEXT : CapabilityOperand<5301, 0, 0, [], [Shader]>;
defm RuntimeDescriptorArrayEXT : CapabilityOperand<5302, 0, 0, [], [Shader]>;
defm InputAttachmentArrayDynamicIndexingEXT : CapabilityOperand<5303, 0, 0, [], [InputAttachment]>;
defm UniformTexelBufferArrayDynamicIndexingEXT : CapabilityOperand<5304, 0, 0, [], [SampledBuffer]>;
defm StorageTexelBufferArrayDynamicIndexingEXT : CapabilityOperand<5305, 0, 0, [], [ImageBuffer]>;
defm UniformBufferArrayNonUniformIndexingEXT : CapabilityOperand<5306, 0, 0, [], [ShaderNonUniformEXT]>;
defm SampledImageArrayNonUniformIndexingEXT : CapabilityOperand<5307, 0, 0, [], [ShaderNonUniformEXT]>;
defm StorageBufferArrayNonUniformIndexingEXT : CapabilityOperand<5308, 0, 0, [], [ShaderNonUniformEXT]>;
defm StorageImageArrayNonUniformIndexingEXT : CapabilityOperand<5309, 0, 0, [], [ShaderNonUniformEXT]>;
defm InputAttachmentArrayNonUniformIndexingEXT : CapabilityOperand<5310, 0, 0, [], [InputAttachment, ShaderNonUniformEXT]>;
defm UniformTexelBufferArrayNonUniformIndexingEXT : CapabilityOperand<5311, 0, 0, [], [SampledBuffer, ShaderNonUniformEXT]>;
defm StorageTexelBufferArrayNonUniformIndexingEXT : CapabilityOperand<5312, 0, 0, [], [ImageBuffer, ShaderNonUniformEXT]>;
defm RayTracingNV : CapabilityOperand<5340, 0, 0, [], [Shader]>;
defm SubgroupShuffleINTEL : CapabilityOperand<5568, 0, 0, [SPV_INTEL_subgroups], []>;
defm SubgroupBufferBlockIOINTEL : CapabilityOperand<5569, 0, 0, [SPV_INTEL_subgroups], []>;
defm SubgroupImageBlockIOINTEL : CapabilityOperand<5570, 0, 0, [SPV_INTEL_subgroups], []>;
defm SubgroupImageMediaBlockIOINTEL : CapabilityOperand<5579, 0, 0, [SPV_INTEL_media_block_io], []>;
defm SubgroupAvcMotionEstimationINTEL : CapabilityOperand<5696, 0, 0, [], []>;
defm SubgroupAvcMotionEstimationIntraINTEL : CapabilityOperand<5697, 0, 0, [], []>;
defm SubgroupAvcMotionEstimationChromaINTEL : CapabilityOperand<5698, 0, 0, [], []>;
defm GroupNonUniformPartitionedNV :
    CapabilityOperand<5297, 0, 0, [SPV_NV_shader_subgroup_partitioned],
                      [GroupNonUniform]>;
defm VulkanMemoryModelKHR : CapabilityOperand<5345, 0, 0, [], []>;
defm VulkanMemoryModelDeviceScopeKHR : CapabilityOperand<5346, 0, 0, [], []>;
defm ImageFootprintNV : CapabilityOperand<5282, 0, 0, [], []>;
defm FragmentBarycentricKHR : CapabilityOperand<5284, 0, 0, [SPV_KHR_fragment_shader_barycentric], [Shader]>;
defm ComputeDerivativeGroupQuadsKHR
    : CapabilityOperand<5288, 0, 0, [SPV_KHR_compute_shader_derivatives],
                        [Shader]>;
def ComputeDerivativeGroupQuadsNV
    : Capability<"ComputeDerivativeGroupQuadsNV", 5288>;
defm DemoteToHelperInvocation : CapabilityOperand<5379, 0x10600, 0, [SPV_EXT_demote_to_helper_invocation], []>;
defm ComputeDerivativeGroupLinearKHR
    : CapabilityOperand<5350, 0, 0, [SPV_KHR_compute_shader_derivatives],
                        [Shader]>;
def ComputeDerivativeGroupLinearNV
    : Capability<"ComputeDerivativeGroupLinearNV", 5350>;
defm FragmentDensityEXT : CapabilityOperand<5291, 0, 0, [], [Shader]>;
defm PhysicalStorageBufferAddressesEXT : CapabilityOperand<5347, 0, 0, [], [Shader]>;
defm CooperativeMatrixNV : CapabilityOperand<5357, 0, 0, [], [Shader]>;
defm ArbitraryPrecisionIntegersALTERA : CapabilityOperand<5844, 0, 0, [SPV_ALTERA_arbitrary_precision_integers], [Int8, Int16]>;
defm OptNoneINTEL : CapabilityOperand<6094, 0, 0, [SPV_INTEL_optnone], []>;
defm OptNoneEXT : CapabilityOperand<6094, 0, 0, [SPV_EXT_optnone], []>;
defm BitInstructions : CapabilityOperand<6025, 0, 0, [SPV_KHR_bit_instructions], []>;
defm QuadControlKHR
    : CapabilityOperand<5087, 0, 0, [SPV_KHR_quad_control], []>;
defm ExpectAssumeKHR : CapabilityOperand<5629, 0, 0, [SPV_KHR_expect_assume], []>;
defm FunctionPointersINTEL : CapabilityOperand<5603, 0, 0, [SPV_INTEL_function_pointers], []>;
defm IndirectReferencesINTEL : CapabilityOperand<5604, 0, 0, [SPV_INTEL_function_pointers], []>;
defm AsmINTEL : CapabilityOperand<5606, 0, 0, [SPV_INTEL_inline_assembly], []>;
defm DotProductInputAll : CapabilityOperand<6016, 0x10600, 0, [SPV_KHR_integer_dot_product], []>;
defm DotProductInput4x8Bit : CapabilityOperand<6017, 0x10600, 0, [SPV_KHR_integer_dot_product], [Int8]>;
defm DotProductInput4x8BitPacked : CapabilityOperand<6018, 0x10600, 0, [SPV_KHR_integer_dot_product], []>;
defm DotProduct : CapabilityOperand<6019, 0x10600, 0, [SPV_KHR_integer_dot_product], []>;
defm GroupNonUniformRotateKHR : CapabilityOperand<6026, 0, 0, [SPV_KHR_subgroup_rotate], [GroupNonUniform]>;
defm FloatControls2
    : CapabilityOperand<6029, 0x10200, 0, [SPV_KHR_float_controls2], []>;
defm AtomicFloat32AddEXT : CapabilityOperand<6033, 0, 0, [SPV_EXT_shader_atomic_float_add], []>;
defm AtomicFloat64AddEXT : CapabilityOperand<6034, 0, 0, [SPV_EXT_shader_atomic_float_add], []>;
defm FmaKHR : CapabilityOperand<6030, 0, 0, [SPV_KHR_fma], []>;
defm AtomicFloat16AddEXT : CapabilityOperand<6095, 0, 0, [SPV_EXT_shader_atomic_float16_add], []>;
defm AtomicBFloat16AddINTEL : CapabilityOperand<6255, 0, 0, [SPV_INTEL_16bit_atomics], [BFloat16TypeKHR]>;
defm AtomicFloat16MinMaxEXT : CapabilityOperand<5616, 0, 0, [SPV_EXT_shader_atomic_float_min_max], []>;
defm AtomicFloat32MinMaxEXT : CapabilityOperand<5612, 0, 0, [SPV_EXT_shader_atomic_float_min_max], []>;
defm AtomicFloat64MinMaxEXT : CapabilityOperand<5613, 0, 0, [SPV_EXT_shader_atomic_float_min_max], []>;
defm AtomicBFloat16MinMaxINTEL : CapabilityOperand<6256, 0, 0, [SPV_INTEL_16bit_atomics], [BFloat16TypeKHR]>;
defm AtomicFloat16VectorNV : CapabilityOperand<5404, 0, 0, [SPV_NV_shader_atomic_fp16_vector], []>;
defm AtomicInt16CompareExchangeINTEL : CapabilityOperand<6260, 0, 0, [SPV_INTEL_16bit_atomics], [Int16]>;
defm Int16AtomicsINTEL : CapabilityOperand<6261, 0, 0, [SPV_INTEL_16bit_atomics], [AtomicInt16CompareExchangeINTEL]>;
defm AtomicBFloat16LoadStoreINTEL : CapabilityOperand<6262, 0, 0, [SPV_INTEL_16bit_atomics], [BFloat16TypeKHR]>;
defm VariableLengthArrayINTEL : CapabilityOperand<5817, 0, 0, [SPV_INTEL_variable_length_array], []>;
defm GroupUniformArithmeticKHR : CapabilityOperand<6400, 0, 0, [SPV_KHR_uniform_group_instructions], []>;
defm USMStorageClassesINTEL : CapabilityOperand<5935, 0, 0, [SPV_INTEL_usm_storage_classes], [Kernel]>;
defm BFloat16ArithmeticEXT : CapabilityOperand<6226, 0, 0, [SPV_EXT_bfloat16_arithmetic], []>;
defm BFloat16ArithmeticINTEL : CapabilityOperand<6226, 0, 0, [SPV_INTEL_bfloat16_arithmetic], []>;
defm BFloat16ConversionINTEL : CapabilityOperand<6115, 0, 0, [SPV_INTEL_bfloat16_conversion], []>;
defm DeviceBarrierINTEL : CapabilityOperand<6185, 0, 0, [SPV_INTEL_device_barrier], []>;
defm GlobalVariableHostAccessINTEL : CapabilityOperand<6187, 0, 0, [SPV_INTEL_global_variable_host_access], []>;
defm HostAccessINTEL : CapabilityOperand<6188, 0, 0, [SPV_INTEL_global_variable_host_access], []>;
defm GlobalVariableFPGADecorationsINTEL : CapabilityOperand<6189, 0, 0, [SPV_INTEL_global_variable_fpga_decorations], []>;
defm CacheControlsINTEL : CapabilityOperand<6441, 0, 0, [SPV_INTEL_cache_controls], []>;
defm CooperativeMatrixKHR : CapabilityOperand<6022, 0, 0, [SPV_KHR_cooperative_matrix], []>;
defm ArithmeticFenceEXT : CapabilityOperand<6144, 0, 0, [SPV_EXT_arithmetic_fence], []>;
defm AbortKHR : CapabilityOperand<5120, 0, 0, [SPV_KHR_abort], []>;
defm SplitBarrierINTEL : CapabilityOperand<6141, 0, 0, [SPV_INTEL_split_barrier], []>;
defm CooperativeMatrixCheckedInstructionsINTEL : CapabilityOperand<6192, 0, 0, [SPV_INTEL_joint_matrix], []>;
defm CooperativeMatrixPrefetchINTEL : CapabilityOperand<6411, 0, 0, [SPV_INTEL_joint_matrix], []>;
defm PackedCooperativeMatrixINTEL : CapabilityOperand<6434, 0, 0, [SPV_INTEL_joint_matrix], []>;
defm CooperativeMatrixInvocationInstructionsINTEL : CapabilityOperand<6435, 0, 0, [SPV_INTEL_joint_matrix], []>;
defm CooperativeMatrixTF32ComponentTypeINTEL : CapabilityOperand<6436, 0, 0, [SPV_INTEL_joint_matrix], []>;
defm CooperativeMatrixBFloat16ComponentTypeINTEL : CapabilityOperand<6437, 0, 0, [SPV_INTEL_joint_matrix], []>;
defm RoundToInfinityINTEL : CapabilityOperand<5582, 0, 0, [SPV_INTEL_float_controls2], []>;
defm FloatingPointModeINTEL : CapabilityOperand<5583, 0, 0, [SPV_INTEL_float_controls2], []>;
defm FunctionFloatControlINTEL : CapabilityOperand<5821, 0, 0, [SPV_INTEL_float_controls2], []>;
defm KernelAttributesINTEL : CapabilityOperand<5892, 0, 0, [SPV_INTEL_kernel_attributes], [Kernel]>;
// TODO-SPIRV: add these once they are used / tested.
// defm FPGAKernelAttributesINTEL : CapabilityOperand<5897, 0, 0, [SPV_INTEL_kernel_attributes], [Kernel]>;
// defm FPGAKernelAttributesv2INTEL : CapabilityOperand<6161, 0, 0, [SPV_INTEL_kernel_attributes], [Kernel]>;
// END TODO-SPIRV
defm LongCompositesINTEL : CapabilityOperand<6089, 0, 0, [SPV_INTEL_long_composites], []>;
defm BindlessImagesINTEL : CapabilityOperand<6528, 0, 0, [SPV_INTEL_bindless_images], []>;
defm MemoryAccessAliasingINTEL : CapabilityOperand<5910, 0, 0, [SPV_INTEL_memory_access_aliasing], []>;
defm FPMaxErrorINTEL : CapabilityOperand<6169, 0, 0, [SPV_INTEL_fp_max_error], []>;
defm TernaryBitwiseFunctionINTEL : CapabilityOperand<6241, 0, 0, [SPV_INTEL_ternary_bitwise_function], []>;
defm SubgroupMatrixMultiplyAccumulateINTEL : CapabilityOperand<6236, 0, 0, [SPV_INTEL_subgroup_matrix_multiply_accumulate], []>;
defm Subgroup2DBlockIOINTEL : CapabilityOperand<6228, 0, 0, [SPV_INTEL_2d_block_io], []>;
defm Subgroup2DBlockTransformINTEL : CapabilityOperand<6229, 0, 0, [SPV_INTEL_2d_block_io], [Subgroup2DBlockIOINTEL]>;
defm Subgroup2DBlockTransposeINTEL : CapabilityOperand<6230, 0, 0, [SPV_INTEL_2d_block_io], [Subgroup2DBlockIOINTEL]>;
defm PredicatedIOINTEL : CapabilityOperand<6257, 0, 0, [SPV_INTEL_predicated_io], []>;
defm Int4TypeINTEL : CapabilityOperand<5112, 0, 0, [SPV_INTEL_int4], []>;
defm Int4CooperativeMatrixINTEL : CapabilityOperand<5114, 0, 0, [SPV_INTEL_int4], [Int4TypeINTEL, CooperativeMatrixKHR]>;
defm TensorFloat32RoundingINTEL : CapabilityOperand<6425, 0, 0, [SPV_INTEL_tensor_float32_conversion], []>;
defm MaskedGatherScatterINTEL : CapabilityOperand<6427, 0, 0, [SPV_INTEL_masked_gather_scatter], []>;
defm RoundedDivideSqrtINTEL : CapabilityOperand<6265, 0, 0, [SPV_INTEL_rounded_divide_sqrt], []>;
defm BFloat16DotProductKHR : CapabilityOperand<5117, 0, 0, [SPV_KHR_bfloat16], [BFloat16TypeKHR]>;
defm BFloat16CooperativeMatrixKHR : CapabilityOperand<5118, 0, 0, [SPV_KHR_bfloat16], [BFloat16TypeKHR, CooperativeMatrixKHR]>;
defm WeakLinkageAMD : CapabilityOperand<5181, 0, 0, [SPV_AMD_weak_linkage], [Linkage]>;
defm BlockingPipesALTERA : CapabilityOperand<5945, 0, 0, [SPV_ALTERA_blocking_pipes], []>;
defm ArbitraryPrecisionFixedPointALTERA : CapabilityOperand<5922, 0, 0, [SPV_ALTERA_arbitrary_precision_fixed_point], []>;
defm ArbitraryPrecisionFloatingPointALTERA : CapabilityOperand<5845, 0, 0,[SPV_ALTERA_arbitrary_precision_floating_point], []>;
defm UnstructuredLoopControlsINTEL : CapabilityOperand<5886, 0, 0, [SPV_INTEL_unstructured_loop_controls], []>;
defm PoisonFreezeKHR : CapabilityOperand<5156, 0, 0, [SPV_KHR_poison_freeze], []>;
defm UntypedPointersKHR : CapabilityOperand<4473, 0, 0, [SPV_KHR_untyped_pointers], []>;
defm UntypedVariableLengthArrayINTEL : CapabilityOperand<6243, 0, 0, [SPV_INTEL_variable_length_array], [VariableLengthArrayINTEL, UntypedPointersKHR]>;
defm LongVectorEXT : CapabilityOperand<5425, 0, 0, [SPV_EXT_long_vector], []>;
defm SigmoidINTEL : CapabilityOperand<6167, 0, 0, [SPV_INTEL_sigmoid], []>;
defm Float8EXT : CapabilityOperand<4212, 0, 0, [SPV_EXT_float8], []>;
defm Float8CooperativeMatrixEXT : CapabilityOperand<4213, 0, 0, [SPV_EXT_float8], [Float8EXT, CooperativeMatrixKHR]>;
defm RegisterLimitsINTEL : CapabilityOperand<6460, 0, 0, [SPV_INTEL_maximum_registers], []>;

//===----------------------------------------------------------------------===//
// Multiclass used to define SourceLanguage enum values and at the same time
// SymbolicOperand entries.
//===----------------------------------------------------------------------===//

def SourceLanguage : GenericEnum, Operand<i32> {
  let FilterClass = "SourceLanguage";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class SourceLanguage<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass SourceLanguageOperand<bits<32> value> {
  def : SourceLanguage<NAME, value>;
  defm : SymbolicOperandWithRequirements<SourceLanguageOperand, value, NAME, 0,
                                         0, [], [], []>;
}

defm Unknown : SourceLanguageOperand<0>;
defm ESSL : SourceLanguageOperand<1>;
defm GLSL : SourceLanguageOperand<2>;
defm OpenCL_C : SourceLanguageOperand<3>;
defm OpenCL_CPP : SourceLanguageOperand<4>;
defm HLSL : SourceLanguageOperand<5>;
defm CPP_for_OpenCL : SourceLanguageOperand<6>;

//===----------------------------------------------------------------------===//
// Multiclass used to define AddressingModel enum values and at the same time
// SymbolicOperand entries with string mnemonics, and capabilities.
//===----------------------------------------------------------------------===//

def AddressingModel : GenericEnum, Operand<i32> {
  let FilterClass = "AddressingModel";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class AddressingModel<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass AddressingModelOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : AddressingModel<NAME, value>;
  defm : SymbolicOperandWithRequirements<AddressingModelOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm Logical : AddressingModelOperand<0, []>;
defm Physical32 : AddressingModelOperand<1, [Addresses]>;
defm Physical64 : AddressingModelOperand<2, [Addresses]>;
defm PhysicalStorageBuffer64EXT : AddressingModelOperand<5348, [PhysicalStorageBufferAddressesEXT]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define ExecutionModel enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def ExecutionModel : GenericEnum, Operand<i32> {
  let FilterClass = "ExecutionModel";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class ExecutionModel<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ExecutionModelOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : ExecutionModel<NAME, value>;
  defm : SymbolicOperandWithRequirements<ExecutionModelOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm Vertex : ExecutionModelOperand<0, [Shader]>;
defm TessellationControl: ExecutionModelOperand<1, [Tessellation]>;
defm TessellationEvaluation: ExecutionModelOperand<2, [Tessellation]>;
defm Geometry: ExecutionModelOperand<3, [Geometry]>;
defm Fragment: ExecutionModelOperand<4, [Shader]>;
defm GLCompute: ExecutionModelOperand<5, [Shader]>;
defm Kernel: ExecutionModelOperand<6, [Kernel]>;
defm TaskNV: ExecutionModelOperand<5267, [MeshShadingNV]>;
defm MeshNV: ExecutionModelOperand<5268, [MeshShadingNV]>;
defm RayGenerationNV: ExecutionModelOperand<5313, [RayTracingNV]>;
defm IntersectionNV: ExecutionModelOperand<5314, [RayTracingNV]>;
defm AnyHitNV: ExecutionModelOperand<5315, [RayTracingNV]>;
defm ClosestHitNV: ExecutionModelOperand<5316, [RayTracingNV]>;
defm MissNV: ExecutionModelOperand<5317, [RayTracingNV]>;
defm CallableNV : ExecutionModelOperand<5318, [RayTracingNV]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define MemoryModel enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def MemoryModel : GenericEnum, Operand<i32> {
  let FilterClass = "MemoryModel";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class MemoryModel<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass MemoryModelOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : MemoryModel<NAME, value>;
  defm : SymbolicOperandWithRequirements<MemoryModelOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm Simple : MemoryModelOperand<0, [Shader]>;
defm GLSL450 : MemoryModelOperand<1, [Shader]>;
defm OpenCL : MemoryModelOperand<2, [Kernel]>;
defm VulkanKHR : MemoryModelOperand<3, [VulkanMemoryModelKHR]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define ExecutionMode enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def ExecutionMode : GenericEnum, Operand<i32> {
  let FilterClass = "ExecutionMode";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class ExecutionMode<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ExecutionModeOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : ExecutionMode<NAME, value>;
  defm : SymbolicOperandWithRequirements<ExecutionModeOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm Invocations : ExecutionModeOperand<0, [Geometry]>;
defm SpacingEqual : ExecutionModeOperand<1, [Tessellation]>;
defm SpacingFractionalEven : ExecutionModeOperand<2, [Tessellation]>;
defm SpacingFractionalOdd : ExecutionModeOperand<3, [Tessellation]>;
defm VertexOrderCw : ExecutionModeOperand<4, [Tessellation]>;
defm VertexOrderCcw : ExecutionModeOperand<5, [Tessellation]>;
defm PixelCenterInteger : ExecutionModeOperand<6, [Shader]>;
defm OriginUpperLeft : ExecutionModeOperand<7, [Shader]>;
defm OriginLowerLeft : ExecutionModeOperand<8, [Shader]>;
defm EarlyFragmentTests : ExecutionModeOperand<9, [Shader]>;
defm PointMode : ExecutionModeOperand<10, [Tessellation]>;
defm Xfb : ExecutionModeOperand<11, [TransformFeedback]>;
defm DepthReplacing : ExecutionModeOperand<12, [Shader]>;
defm DepthGreater : ExecutionModeOperand<14, [Shader]>;
defm DepthLess : ExecutionModeOperand<15, [Shader]>;
defm DepthUnchanged : ExecutionModeOperand<16, [Shader]>;
defm LocalSize : ExecutionModeOperand<17, []>;
defm LocalSizeHint : ExecutionModeOperand<18, [Kernel]>;
defm InputPoints : ExecutionModeOperand<19, [Geometry]>;
defm InputLines : ExecutionModeOperand<20, [Geometry]>;
defm InputLinesAdjacency : ExecutionModeOperand<21, [Geometry]>;
defm Triangles : ExecutionModeOperand<22, [Geometry]>;
defm InputTrianglesAdjacency : ExecutionModeOperand<23, [Geometry]>;
defm Quads : ExecutionModeOperand<24, [Tessellation]>;
defm Isolines : ExecutionModeOperand<25, [Tessellation]>;
defm OutputVertices : ExecutionModeOperand<26, [Geometry]>;
defm OutputPoints : ExecutionModeOperand<27, [Geometry]>;
defm OutputLineStrip : ExecutionModeOperand<28, [Geometry]>;
defm OutputTriangleStrip : ExecutionModeOperand<29, [Geometry]>;
defm VecTypeHint : ExecutionModeOperand<30, [Kernel]>;
defm ContractionOff : ExecutionModeOperand<31, [Kernel]>;
defm Initializer : ExecutionModeOperand<33, [Kernel]>;
defm Finalizer : ExecutionModeOperand<34, [Kernel]>;
defm SubgroupSize : ExecutionModeOperand<35, [SubgroupDispatch]>;
defm SubgroupsPerWorkgroup : ExecutionModeOperand<36, [SubgroupDispatch]>;
defm SubgroupsPerWorkgroupId : ExecutionModeOperand<37, [SubgroupDispatch]>;
defm LocalSizeId : ExecutionModeOperand<38, []>;
defm LocalSizeHintId : ExecutionModeOperand<39, [Kernel]>;
defm PostDepthCoverage : ExecutionModeOperand<4446, [SampleMaskPostDepthCoverage]>;
defm DenormPreserve : ExecutionModeOperand<4459, [DenormPreserve]>;
defm DenormFlushToZero : ExecutionModeOperand<4460, [DenormFlushToZero]>;
defm SignedZeroInfNanPreserve : ExecutionModeOperand<4461, [SignedZeroInfNanPreserve]>;
defm RoundingModeRTE : ExecutionModeOperand<4462, [RoundingModeRTE]>;
defm RoundingModeRTZ : ExecutionModeOperand<4463, [RoundingModeRTZ]>;
defm StencilRefReplacingEXT : ExecutionModeOperand<5027, [StencilExportEXT]>;
defm QuadDerivativesKHR : ExecutionModeOperand<5088, [QuadControlKHR]>;
defm RequireFullQuadsKHR : ExecutionModeOperand<5089, [QuadControlKHR]>;
defm OutputLinesNV : ExecutionModeOperand<5269, [MeshShadingNV]>;
defm DerivativeGroupQuadsKHR
    : ExecutionModeOperand<5289, [ComputeDerivativeGroupQuadsKHR]>;
def DerivativeGroupQuadsNV : ExecutionMode<"DerivativeGroupQuadsNV", 5289>;
defm DerivativeGroupLinearKHR
    : ExecutionModeOperand<5290, [ComputeDerivativeGroupLinearKHR]>;
def DerivativeGroupLinearNV : ExecutionMode<"DerivativeGroupLinearNV", 5290>;
defm OutputTrianglesNV : ExecutionModeOperand<5298, [MeshShadingNV]>;
defm RoundingModeRTPINTEL : ExecutionModeOperand<5620, [RoundToInfinityINTEL]>;
defm RoundingModeRTNINTEL : ExecutionModeOperand<5621, [RoundToInfinityINTEL]>;
defm FloatingPointModeALTINTEL : ExecutionModeOperand<5622, [FloatingPointModeINTEL]>;
defm FloatingPointModeIEEEINTEL : ExecutionModeOperand<5623, [FloatingPointModeINTEL]>;
defm MaxWorkgroupSizeINTEL : ExecutionModeOperand<5893, [KernelAttributesINTEL]>;
defm ArithmeticPoisonKHR : ExecutionModeOperand<5157, [PoisonFreezeKHR]>;
// TODO-SPIRV: Add the following once they are used / tested.
// defm MaxWorkDimINTEL : ExecutionModeOperand<5894, [KernelAttributesINTEL]>;
// defm NoGlobalOffsetINTEL : ExecutionModeOperand<5895, [KernelAttributesINTEL]>;
// defm NumSIMDWorkitemsINTEL : ExecutionModeOperand<5896, [FPGAKernelAttributesINTEL]>;
// defm SchedulerTargetFmaxMhzINTEL : ExecutionModeOperand<5903, [FPGAKernelAttributesINTEL]>;
// defm StreamingInterfaceINTEL : ExecutionModeOperand<6154, [FPGAKernelAttributesv2INTEL]>;
// defm RegisterMapInterfaceINTEL : ExecutionModeOperand<6160, [FPGAKernelAttributesv2INTEL]>;
// END TODO-SPIRV
defm FPFastMathDefault : ExecutionModeOperand<6028, [FloatControls2]>;
defm MaximallyReconvergesKHR : ExecutionModeOperand<6023, [Shader]>;
defm MaximumRegistersINTEL : ExecutionModeOperand<6461, [RegisterLimitsINTEL]>;
defm MaximumRegistersIdINTEL : ExecutionModeOperand<6462, [RegisterLimitsINTEL]>;
defm NamedMaximumRegistersINTEL : ExecutionModeOperand<6463, [RegisterLimitsINTEL]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define StorageClass enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def StorageClass : GenericEnum, Operand<i32> {
  let FilterClass = "StorageClass";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class StorageClass<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass StorageClassOperand<bits<32> value, list<Extension> reqExtensions, list<Capability> reqCapabilities, bits<32> minVersion = 0> {
  def : StorageClass<NAME, value>;
  defm : SymbolicOperandWithRequirements<StorageClassOperand, value, NAME,
                                         minVersion, 0, reqExtensions,
                                         reqCapabilities, []>;
}

defm UniformConstant : StorageClassOperand<0, [], []>;
defm Input : StorageClassOperand<1, [], []>;
defm Uniform : StorageClassOperand<2, [], [Shader]>;
defm Output : StorageClassOperand<3, [], [Shader]>;
defm Workgroup : StorageClassOperand<4, [], []>;
defm CrossWorkgroup : StorageClassOperand<5, [], []>;
defm Private : StorageClassOperand<6, [], [Shader]>;
defm Function : StorageClassOperand<7, [], []>;
defm Generic : StorageClassOperand<8, [], [GenericPointer]>;
defm PushConstant : StorageClassOperand<9, [], [Shader]>;
defm AtomicCounter : StorageClassOperand<10, [], [AtomicStorage]>;
defm Image : StorageClassOperand<11, [], []>;
defm StorageBuffer : StorageClassOperand<12, [SPV_KHR_storage_buffer_storage_class], [Shader], 0x10300>;
defm CallableDataNV : StorageClassOperand<5328, [], [RayTracingNV]>;
defm IncomingCallableDataNV : StorageClassOperand<5329, [], [RayTracingNV]>;
defm RayPayloadNV : StorageClassOperand<5338, [], [RayTracingNV]>;
defm HitAttributeNV : StorageClassOperand<5339, [], [RayTracingNV]>;
defm IncomingRayPayloadNV : StorageClassOperand<5342, [], [RayTracingNV]>;
defm ShaderRecordBufferNV : StorageClassOperand<5343, [], [RayTracingNV]>;
defm PhysicalStorageBufferEXT : StorageClassOperand<5349, [], [PhysicalStorageBufferAddressesEXT]>;
defm CodeSectionINTEL : StorageClassOperand<5605, [SPV_INTEL_function_pointers], [FunctionPointersINTEL]>;
defm DeviceOnlyINTEL : StorageClassOperand<5936, [SPV_INTEL_usm_storage_classes], [USMStorageClassesINTEL]>;
defm HostOnlyINTEL : StorageClassOperand<5937, [SPV_INTEL_usm_storage_classes], [USMStorageClassesINTEL]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Dim enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def Dim : GenericEnum, Operand<i32> {
  let FilterClass = "Dim";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class Dim<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass DimOperand<bits<32> value, string mnemonic, list<Capability> reqCapabilities> {
  def NAME : Dim<NAME, value>;
  defm : SymbolicOperandWithRequirements<DimOperand, value, mnemonic, 0, 0, [],
                                         reqCapabilities, []>;
}

defm DIM_1D : DimOperand<0, "1D", [Sampled1D, Image1D]>;
defm DIM_2D : DimOperand<1, "2D", [Shader, Kernel, ImageMSArray]>;
defm DIM_3D : DimOperand<2, "3D", []>;
defm DIM_Cube : DimOperand<3, "Cube", [Shader, ImageCubeArray]>;
defm DIM_Rect : DimOperand<4, "Rect", [SampledRect, ImageRect]>;
defm DIM_Buffer : DimOperand<5, "Buffer", [SampledBuffer, ImageBuffer]>;
defm DIM_SubpassData : DimOperand<6, "SubpassData", [InputAttachment]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define SamplerAddressingMode enum values and at the same
// time SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def SamplerAddressingMode : GenericEnum, Operand<i32> {
  let FilterClass = "SamplerAddressingMode";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class SamplerAddressingMode<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass SamplerAddressingModeOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : SamplerAddressingMode<NAME, value>;
  defm : SymbolicOperandWithRequirements<SamplerAddressingModeOperand, value,
                                         NAME, 0, 0, [], reqCapabilities, []>;
}

defm None : SamplerAddressingModeOperand<0, [Kernel]>;
defm ClampToEdge : SamplerAddressingModeOperand<1, [Kernel]>;
defm Clamp : SamplerAddressingModeOperand<2, [Kernel]>;
defm Repeat : SamplerAddressingModeOperand<3, [Kernel]>;
defm RepeatMirrored : SamplerAddressingModeOperand<4, [Kernel]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define SamplerFilterMode enum values and at the same
// time SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def SamplerFilterMode : GenericEnum, Operand<i32> {
  let FilterClass = "SamplerFilterMode";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class SamplerFilterMode<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass SamplerFilterModeOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : SamplerFilterMode<NAME, value>;
  defm : SymbolicOperandWithRequirements<SamplerFilterModeOperand, value, NAME,
                                         0, 0, [], reqCapabilities, []>;
}

defm Nearest : SamplerFilterModeOperand<0, [Kernel]>;
defm Linear : SamplerFilterModeOperand<1, [Kernel]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define ImageFormat enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def ImageFormat : GenericEnum, Operand<i32> {
  let FilterClass = "ImageFormat";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class ImageFormat<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ImageFormatOperand<bits<32> value, list<Capability> reqCapabilities> {
  def NAME : ImageFormat<NAME, value>;
  defm : SymbolicOperandWithRequirements<ImageFormatOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm Unknown : ImageFormatOperand<0, []>;
defm Rgba32f : ImageFormatOperand<1, [Shader]>;
defm Rgba16f : ImageFormatOperand<2, [Shader]>;
defm R32f : ImageFormatOperand<3, [Shader]>;
defm Rgba8 : ImageFormatOperand<4, [Shader]>;
defm Rgba8Snorm : ImageFormatOperand<5, [Shader]>;
defm Rg32f : ImageFormatOperand<6, [StorageImageExtendedFormats]>;
defm Rg16f : ImageFormatOperand<7, [StorageImageExtendedFormats]>;
defm R11fG11fB10f : ImageFormatOperand<8, [StorageImageExtendedFormats]>;
defm R16f : ImageFormatOperand<9, [StorageImageExtendedFormats]>;
defm Rgba16 : ImageFormatOperand<10, [StorageImageExtendedFormats]>;
defm Rgb10A2 : ImageFormatOperand<11, [StorageImageExtendedFormats]>;
defm Rg16 : ImageFormatOperand<12, [StorageImageExtendedFormats]>;
defm Rg8 : ImageFormatOperand<13, [StorageImageExtendedFormats]>;
defm R16 : ImageFormatOperand<14, [StorageImageExtendedFormats]>;
defm R8 : ImageFormatOperand<15, [StorageImageExtendedFormats]>;
defm Rgba16Snorm : ImageFormatOperand<16, [StorageImageExtendedFormats]>;
defm Rg16Snorm : ImageFormatOperand<17, [StorageImageExtendedFormats]>;
defm Rg8Snorm : ImageFormatOperand<18, [StorageImageExtendedFormats]>;
defm R16Snorm : ImageFormatOperand<19, [StorageImageExtendedFormats]>;
defm R8Snorm : ImageFormatOperand<20, [StorageImageExtendedFormats]>;
defm Rgba32i : ImageFormatOperand<21, [Shader]>;
defm Rgba16i : ImageFormatOperand<22, [Shader]>;
defm Rgba8i : ImageFormatOperand<23, [Shader]>;
defm R32i : ImageFormatOperand<24, [Shader]>;
defm Rg32i : ImageFormatOperand<25, [StorageImageExtendedFormats]>;
defm Rg16i : ImageFormatOperand<26, [StorageImageExtendedFormats]>;
defm Rg8i : ImageFormatOperand<27, [StorageImageExtendedFormats]>;
defm R16i : ImageFormatOperand<28, [StorageImageExtendedFormats]>;
defm R8i : ImageFormatOperand<29, [StorageImageExtendedFormats]>;
defm Rgba32ui : ImageFormatOperand<30, [Shader]>;
defm Rgba16ui : ImageFormatOperand<31, [Shader]>;
defm Rgba8ui : ImageFormatOperand<32, [Shader]>;
defm R32ui : ImageFormatOperand<33, [Shader]>;
defm Rgb10a2ui : ImageFormatOperand<34, [StorageImageExtendedFormats]>;
defm Rg32ui : ImageFormatOperand<35, [StorageImageExtendedFormats]>;
defm Rg16ui : ImageFormatOperand<36, [StorageImageExtendedFormats]>;
defm Rg8ui : ImageFormatOperand<37, [StorageImageExtendedFormats]>;
defm R16ui : ImageFormatOperand<38, [StorageImageExtendedFormats]>;
defm R8ui : ImageFormatOperand<39, [StorageImageExtendedFormats]>;
defm R64ui : ImageFormatOperand<40, [Int64ImageEXT]>;
defm R64i : ImageFormatOperand<41, [Int64ImageEXT]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define ImageChannelOrder enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def ImageChannelOrder : GenericEnum, Operand<i32> {
  let FilterClass = "ImageChannelOrder";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class ImageChannelOrder<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ImageChannelOrderOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : ImageChannelOrder<NAME, value>;
  defm : SymbolicOperandWithRequirements<ImageChannelOrderOperand, value, NAME,
                                         0, 0, [], reqCapabilities, []>;
}

defm R : ImageChannelOrderOperand<0, [Kernel]>;
defm A : ImageChannelOrderOperand<1, [Kernel]>;
defm RG : ImageChannelOrderOperand<2, [Kernel]>;
defm RA : ImageChannelOrderOperand<3, [Kernel]>;
defm RGB : ImageChannelOrderOperand<4, [Kernel]>;
defm RGBA : ImageChannelOrderOperand<5, [Kernel]>;
defm BGRA : ImageChannelOrderOperand<6, [Kernel]>;
defm ARGB : ImageChannelOrderOperand<7, [Kernel]>;
defm Intensity : ImageChannelOrderOperand<8, [Kernel]>;
defm Luminance : ImageChannelOrderOperand<9, [Kernel]>;
defm Rx : ImageChannelOrderOperand<10, [Kernel]>;
defm RGx : ImageChannelOrderOperand<11, [Kernel]>;
defm RGBx : ImageChannelOrderOperand<12, [Kernel]>;
defm Depth : ImageChannelOrderOperand<13, [Kernel]>;
defm DepthStencil : ImageChannelOrderOperand<14, [Kernel]>;
defm sRGB : ImageChannelOrderOperand<15, [Kernel]>;
defm sRGBx : ImageChannelOrderOperand<16, [Kernel]>;
defm sRGBA : ImageChannelOrderOperand<17, [Kernel]>;
defm sBGRA : ImageChannelOrderOperand<18, [Kernel]>;
defm ABGR : ImageChannelOrderOperand<19, [Kernel]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define ImageChannelDataType enum values and at the same
// time SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def ImageChannelDataType : GenericEnum, Operand<i32> {
  let FilterClass = "ImageChannelDataType";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class ImageChannelDataType<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ImageChannelDataTypeOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : ImageChannelDataType<NAME, value>;
  defm : SymbolicOperandWithRequirements<ImageChannelDataTypeOperand, value,
                                         NAME, 0, 0, [], reqCapabilities, []>;
}

defm SnormInt8 : ImageChannelDataTypeOperand<0, []>;
defm SnormInt16 : ImageChannelDataTypeOperand<1, []>;
defm UnormInt8 : ImageChannelDataTypeOperand<2, [Kernel]>;
defm UnormInt16 : ImageChannelDataTypeOperand<3, [Kernel]>;
defm UnormShort565 : ImageChannelDataTypeOperand<4, [Kernel]>;
defm UnormShort555 : ImageChannelDataTypeOperand<5, [Kernel]>;
defm UnormInt101010 : ImageChannelDataTypeOperand<6, [Kernel]>;
defm SignedInt8 : ImageChannelDataTypeOperand<7, [Kernel]>;
defm SignedInt16 : ImageChannelDataTypeOperand<8, [Kernel]>;
defm SignedInt32 : ImageChannelDataTypeOperand<9, [Kernel]>;
defm UnsignedInt8 : ImageChannelDataTypeOperand<10, [Kernel]>;
defm UnsignedInt16 : ImageChannelDataTypeOperand<11, [Kernel]>;
defm UnsigendInt32 : ImageChannelDataTypeOperand<12, [Kernel]>;
defm HalfFloat : ImageChannelDataTypeOperand<13, [Kernel]>;
defm Float : ImageChannelDataTypeOperand<14, [Kernel]>;
defm UnormInt24 : ImageChannelDataTypeOperand<15, [Kernel]>;
defm UnormInt101010_2 : ImageChannelDataTypeOperand<16, [Kernel]>;
defm UnsignedIntRaw10EXT : ImageChannelDataTypeOperand<17, [Kernel]>;
defm UnsignedIntRaw12EXT : ImageChannelDataTypeOperand<18, [Kernel]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define ImageOperand enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def ImageOperand : GenericEnum, Operand<i32> {
  let FilterClass = "ImageOperand";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class ImageOperand<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ImageOperandOperand<bits<32> value, list<Capability> reqCapabilities, bits<32> minVersion = 0> {
  def : ImageOperand<NAME, value>;
  defm : SymbolicOperandWithRequirements<ImageOperandOperand, value, NAME,
                                         minVersion, 0, [], reqCapabilities,
                                         []>;
}

defm None : ImageOperandOperand<0x0, []>;
defm Bias : ImageOperandOperand<0x1, [Shader]>;
defm Lod : ImageOperandOperand<0x2, []>;
defm Grad : ImageOperandOperand<0x4, []>;
defm ConstOffset : ImageOperandOperand<0x8, []>;
defm Offset : ImageOperandOperand<0x10, [ImageGatherExtended]>;
defm ConstOffsets : ImageOperandOperand<0x20, [ImageGatherExtended]>;
defm Sample : ImageOperandOperand<0x40, []>;
defm MinLod : ImageOperandOperand<0x80, [MinLod]>;
defm MakeTexelAvailableKHR : ImageOperandOperand<0x100, [VulkanMemoryModelKHR]>;
defm MakeTexelVisibleKHR : ImageOperandOperand<0x200, [VulkanMemoryModelKHR]>;
defm NonPrivateTexelKHR : ImageOperandOperand<0x400, [VulkanMemoryModelKHR]>;
defm VolatileTexelKHR : ImageOperandOperand<0x800, [VulkanMemoryModelKHR]>;
defm SignExtend : ImageOperandOperand<0x1000, [], 0x10400>;
defm ZeroExtend : ImageOperandOperand<0x2000, [], 0x10400>;

//===----------------------------------------------------------------------===//
// Multiclass used to define FPFastMathMode enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def FPFastMathMode : GenericEnum, Operand<i32> {
  let FilterClass = "FPFastMathMode";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class FPFastMathMode<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass FPFastMathModeOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : FPFastMathMode<NAME, value>;
  defm : SymbolicOperandWithRequirements<FPFastMathModeOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm None : FPFastMathModeOperand<0x0, []>;
defm NotNaN : FPFastMathModeOperand<0x1, [Kernel]>;
defm NotInf : FPFastMathModeOperand<0x2, [Kernel]>;
defm NSZ : FPFastMathModeOperand<0x4, [Kernel]>;
defm AllowRecip : FPFastMathModeOperand<0x8, [Kernel]>;
defm Fast : FPFastMathModeOperand<0x10, [Kernel]>;
defm AllowContract : FPFastMathModeOperand<0x10000, [FloatControls2]>;
defm AllowReassoc : FPFastMathModeOperand<0x20000, [FloatControls2]>;
defm AllowTransform : FPFastMathModeOperand<0x40000, [FloatControls2]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define FPRoundingMode enum values and at the same time
// SymbolicOperand entries with string mnemonics.
//===----------------------------------------------------------------------===//

def FPRoundingMode : GenericEnum, Operand<i32> {
  let FilterClass = "FPRoundingMode";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class FPRoundingMode<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass FPRoundingModeOperand<bits<32> value> {
  def NAME : FPRoundingMode<NAME, value>;
  defm : SymbolicOperandWithRequirements<FPRoundingModeOperand, value, NAME, 0,
                                         0, [], [], []>;
}

defm RTE : FPRoundingModeOperand<0>;
defm RTZ : FPRoundingModeOperand<1>;
defm RTP : FPRoundingModeOperand<2>;
defm RTN : FPRoundingModeOperand<3>;

//===----------------------------------------------------------------------===//
// Multiclass used to define LinkageType enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def LinkageType : GenericEnum, Operand<i32> {
  let FilterClass = "LinkageType";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class LinkageType<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass LinkageTypeOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : LinkageType<NAME, value>;
  defm : SymbolicOperandWithRequirements<LinkageTypeOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm Export : LinkageTypeOperand<0, [Linkage]>;
defm Import : LinkageTypeOperand<1, [Linkage]>;
defm LinkOnceODR : LinkageTypeOperand<2, [Linkage]>;
defm WeakAMD : LinkageTypeOperand<3, [WeakLinkageAMD]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define AccessQualifier enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def AccessQualifier : GenericEnum, Operand<i32> {
  let FilterClass = "AccessQualifier";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class AccessQualifier<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass AccessQualifierOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : AccessQualifier<NAME, value>;
  defm : SymbolicOperandWithRequirements<AccessQualifierOperand, value, NAME, 0,
                                         0, [], reqCapabilities, []>;
}

defm ReadOnly : AccessQualifierOperand<0, [Kernel]>;
defm WriteOnly : AccessQualifierOperand<1, [Kernel]>;
defm ReadWrite : AccessQualifierOperand<2, [Kernel]>;
defm None : AccessQualifierOperand<3, []>;

//===----------------------------------------------------------------------===//
// Multiclass used to define FunctionParameterAttribute enum values and at the
// same time SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def FunctionParameterAttribute : GenericEnum, Operand<i32> {
  let FilterClass = "FunctionParameterAttribute";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class FunctionParameterAttribute<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass FunctionParameterAttributeOperand<bits<32> value, list<Capability> reqCapabilities> {
  def : FunctionParameterAttribute<NAME, value>;
  defm : SymbolicOperandWithRequirements<FunctionParameterAttributeOperand,
                                         value, NAME, 0, 0, [],
                                         reqCapabilities, []>;
}

defm Zext : FunctionParameterAttributeOperand<0, [Kernel]>;
defm Sext : FunctionParameterAttributeOperand<1, [Kernel]>;
defm ByVal : FunctionParameterAttributeOperand<2, [Kernel]>;
defm Sret : FunctionParameterAttributeOperand<3, [Kernel]>;
defm NoAlias : FunctionParameterAttributeOperand<4, [Kernel]>;
defm NoCapture : FunctionParameterAttributeOperand<5, [Kernel]>;
defm NoWrite : FunctionParameterAttributeOperand<6, [Kernel]>;
defm NoReadWrite : FunctionParameterAttributeOperand<7, [Kernel]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Decoration enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def Decoration : GenericEnum, Operand<i32> {
  let FilterClass = "Decoration";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class Decoration<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass DecorationOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : Decoration<NAME, value>;
  defm : SymbolicOperandWithRequirements<DecorationOperand, value, NAME,
                                         minVersion, maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm RelaxedPrecision : DecorationOperand<0, 0, 0, [], [Shader]>;
defm SpecId : DecorationOperand<1, 0, 0, [], [Shader, Kernel]>;
defm Block : DecorationOperand<2, 0, 0, [], [Shader]>;
defm BufferBlock : DecorationOperand<3, 0, 0x10300, [], [Shader]>;
defm RowMajor : DecorationOperand<4, 0, 0, [], [Matrix]>;
defm ColMajor : DecorationOperand<5, 0, 0, [], [Matrix]>;
defm ArrayStride : DecorationOperand<6, 0, 0, [], [Shader]>;
defm MatrixStride : DecorationOperand<7, 0, 0, [], [Matrix]>;
defm GLSLShared : DecorationOperand<8, 0, 0, [], [Shader]>;
defm GLSLPacked : DecorationOperand<9, 0, 0, [], [Shader]>;
defm CPacked : DecorationOperand<10, 0, 0, [], [Kernel]>;
defm BuiltIn : DecorationOperand<11, 0, 0, [], []>;
defm NoPerspective : DecorationOperand<13, 0, 0, [], [Shader]>;
defm Flat : DecorationOperand<14, 0, 0, [], [Shader]>;
defm Patch : DecorationOperand<15, 0, 0, [], [Tessellation]>;
defm Centroid : DecorationOperand<16, 0, 0, [], [Shader]>;
defm Sample : DecorationOperand<17, 0, 0, [], [SampleRateShading]>;
defm Invariant : DecorationOperand<18, 0, 0, [], [Shader]>;
defm Restrict : DecorationOperand<19, 0, 0, [], []>;
defm Aliased : DecorationOperand<20, 0, 0, [], []>;
defm Volatile : DecorationOperand<21, 0, 0, [], []>;
defm Constant : DecorationOperand<22, 0, 0, [], [Kernel]>;
defm Coherent : DecorationOperand<23, 0, 0, [], []>;
defm NonWritable : DecorationOperand<24, 0, 0, [], []>;
defm NonReadable : DecorationOperand<25, 0, 0, [], []>;
defm Uniform : DecorationOperand<26, 0, 0, [], [Shader]>;
defm UniformId : DecorationOperand<27, 0x10400, 0, [], [Shader]>;
defm SaturatedConversion : DecorationOperand<28, 0, 0, [], [Kernel]>;
defm Stream : DecorationOperand<29, 0, 0, [], [GeometryStreams]>;
defm Location : DecorationOperand<30, 0, 0, [], [Shader]>;
defm Component : DecorationOperand<31, 0, 0, [], [Shader]>;
defm Index : DecorationOperand<32, 0, 0, [], [Shader]>;
defm Binding : DecorationOperand<33, 0, 0, [], [Shader]>;
defm DescriptorSet : DecorationOperand<34, 0, 0, [], [Shader]>;
defm Offset : DecorationOperand<35, 0, 0, [], [Shader]>;
defm XfbBuffer : DecorationOperand<36, 0, 0, [], [TransformFeedback]>;
defm XfbStride : DecorationOperand<37, 0, 0, [], [TransformFeedback]>;
defm FuncParamAttr : DecorationOperand<38, 0, 0, [], [Kernel]>;
defm FPRoundingMode : DecorationOperand<39, 0, 0, [], []>;
defm FPFastMathMode : DecorationOperand<40, 0, 0, [], [Kernel, FloatControls2]>;
defm LinkageAttributes : DecorationOperand<41, 0, 0, [], [Linkage]>;
defm NoContraction : DecorationOperand<42, 0, 0, [], [Shader]>;
defm InputAttachmentIndex : DecorationOperand<43, 0, 0, [], [InputAttachment]>;
defm Alignment : DecorationOperand<44, 0, 0, [], [Kernel]>;
defm MaxByteOffset : DecorationOperand<45, 0x10100, 0, [], [Addresses]>;
defm AlignmentId : DecorationOperand<46, 0x10200, 0, [], [Kernel]>;
defm MaxByteOffsetId : DecorationOperand<47, 0x10200, 0, [], [Addresses]>;
defm NoSignedWrap : DecorationOperand<4469, 0x10400, 0, [SPV_KHR_no_integer_wrap_decoration], []>;
defm NoUnsignedWrap : DecorationOperand<4470, 0x10400, 0, [SPV_KHR_no_integer_wrap_decoration], []>;
defm ExplicitInterpAMD : DecorationOperand<4999, 0, 0, [], []>;
defm OverrideCoverageNV : DecorationOperand<5248, 0, 0, [], [SampleMaskOverrideCoverageNV]>;
defm PassthroughNV : DecorationOperand<5250, 0, 0, [], [GeometryShaderPassthroughNV]>;
defm ViewportRelativeNV : DecorationOperand<5252, 0, 0, [], [ShaderViewportMaskNV]>;
defm SecondaryViewportRelativeNV : DecorationOperand<5256, 0, 0, [], [ShaderStereoViewNV]>;
defm PerPrimitiveNV : DecorationOperand<5271, 0, 0, [], [MeshShadingNV]>;
defm PerViewNV : DecorationOperand<5272, 0, 0, [], [MeshShadingNV]>;
defm PerVertexNV : DecorationOperand<5273, 0, 0, [], [FragmentBarycentricKHR]>;
defm NonUniformEXT : DecorationOperand<5300, 0, 0, [], [ShaderNonUniformEXT]>;
defm CountBuffer : DecorationOperand<5634, 0, 0, [], []>;
defm UserSemantic : DecorationOperand<5635, 0, 0, [], []>;
defm RestrictPointerEXT : DecorationOperand<5355, 0, 0, [], [PhysicalStorageBufferAddressesEXT]>;
defm AliasedPointerEXT : DecorationOperand<5356, 0, 0, [], [PhysicalStorageBufferAddressesEXT]>;
defm ReferencedIndirectlyINTEL : DecorationOperand<5602, 0, 0, [], [IndirectReferencesINTEL]>;
defm ClobberINTEL : DecorationOperand<5607, 0, 0, [SPV_INTEL_inline_assembly], [AsmINTEL]>;
defm SideEffectsINTEL : DecorationOperand<5608, 0, 0, [SPV_INTEL_inline_assembly], [AsmINTEL]>;
defm ArgumentAttributeINTEL : DecorationOperand<6409, 0, 0, [], [FunctionPointersINTEL]>;
defm CacheControlLoadINTEL : DecorationOperand<6442, 0, 0, [], [CacheControlsINTEL]>;
defm CacheControlStoreINTEL : DecorationOperand<6443, 0, 0, [], [CacheControlsINTEL]>;
defm HostAccessINTEL : DecorationOperand<6188, 0, 0, [], [GlobalVariableHostAccessINTEL]>;
defm InitModeINTEL : DecorationOperand<6190, 0, 0, [], [GlobalVariableFPGADecorationsINTEL]>;
defm ImplementInRegisterMapINTEL : DecorationOperand<6191, 0, 0, [], [GlobalVariableFPGADecorationsINTEL]>;
defm FunctionRoundingModeINTEL : DecorationOperand<5822, 0, 0, [], [FunctionFloatControlINTEL]>;
defm FunctionDenormModeINTEL : DecorationOperand<5823, 0, 0, [], [FunctionFloatControlINTEL]>;
defm FunctionFloatingPointModeINTEL : DecorationOperand<6080, 0, 0, [], [FunctionFloatControlINTEL]>;
defm AliasScopeINTEL : DecorationOperand<5914, 0, 0, [], [MemoryAccessAliasingINTEL]>;
defm NoAliasINTEL : DecorationOperand<5915, 0, 0, [], [MemoryAccessAliasingINTEL]>;
defm FPMaxErrorDecorationINTEL : DecorationOperand<6170, 0, 0, [], [FPMaxErrorINTEL]>;
defm SaturatedToLargestFloat8NormalConversionEXT : DecorationOperand<4216, 0, 0, [SPV_EXT_float8], [Float8EXT]>;
// Internal-only sentinel; intercepted by SPIRVModuleAnalysis, never emitted.
defm AuxDataInstructionMetadata : DecorationOperand<0xFFFF, 0, 0, [], []>;

//===----------------------------------------------------------------------===//
// Multiclass used to define BuiltIn enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def BuiltIn : GenericEnum, Operand<i32> {
  let FilterClass = "BuiltIn";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class BuiltIn<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass BuiltInOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def NAME : BuiltIn<NAME, value>;
  defm : SymbolicOperandWithRequirements<BuiltInOperand, value, NAME,
                                         minVersion, maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm Position : BuiltInOperand<0, 0, 0, [], [Shader]>;
defm PointSize : BuiltInOperand<1, 0, 0, [], [Shader]>;
defm ClipDistanceVariable : BuiltInOperand<3, 0, 0, [], [ClipDistance]>;
defm CullDistanceVariable : BuiltInOperand<4, 0, 0, [], [CullDistance]>;
defm VertexId : BuiltInOperand<5, 0, 0, [], [Shader]>;
defm InstanceId : BuiltInOperand<6, 0, 0, [], [Shader]>;
defm PrimitiveId : BuiltInOperand<7, 0, 0, [], [Geometry, Tessellation, RayTracingNV]>;
defm InvocationId : BuiltInOperand<8, 0, 0, [], [Geometry, Tessellation]>;
defm Layer : BuiltInOperand<9, 0, 0, [], [Geometry]>;
defm ViewportIndex : BuiltInOperand<10, 0, 0, [], [MultiViewport]>;
defm TessLevelOuter : BuiltInOperand<11, 0, 0, [], [Tessellation]>;
defm TessLevelInner : BuiltInOperand<12, 0, 0, [], [Tessellation]>;
defm TessCoord : BuiltInOperand<13, 0, 0, [], [Tessellation]>;
defm PatchVertices : BuiltInOperand<14, 0, 0, [], [Tessellation]>;
defm FragCoord : BuiltInOperand<15, 0, 0, [], [Shader]>;
defm PointCoord : BuiltInOperand<16, 0, 0, [], [Shader]>;
defm FrontFacing : BuiltInOperand<17, 0, 0, [], [Shader]>;
defm SampleId : BuiltInOperand<18, 0, 0, [], [SampleRateShading]>;
defm SamplePosition : BuiltInOperand<19, 0, 0, [], [SampleRateShading]>;
defm SampleMask : BuiltInOperand<20, 0, 0, [], [Shader]>;
defm FragDepth : BuiltInOperand<22, 0, 0, [], [Shader]>;
defm HelperInvocation : BuiltInOperand<23, 0, 0, [], [Shader]>;
defm NumWorkgroups : BuiltInOperand<24, 0, 0, [], []>;
defm WorkgroupSize : BuiltInOperand<25, 0, 0, [], []>;
defm WorkgroupId : BuiltInOperand<26, 0, 0, [], []>;
defm LocalInvocationId : BuiltInOperand<27, 0, 0, [], []>;
defm GlobalInvocationId : BuiltInOperand<28, 0, 0, [], []>;
defm LocalInvocationIndex : BuiltInOperand<29, 0, 0, [], []>;
defm WorkDim : BuiltInOperand<30, 0, 0, [], [Kernel]>;
defm GlobalSize : BuiltInOperand<31, 0, 0, [], [Kernel]>;
defm EnqueuedWorkgroupSize : BuiltInOperand<32, 0, 0, [], [Kernel]>;
defm GlobalOffset : BuiltInOperand<33, 0, 0, [], [Kernel]>;
defm GlobalLinearId : BuiltInOperand<34, 0, 0, [], [Kernel]>;
defm SubgroupSize : BuiltInOperand<36, 0, 0, [], [Kernel, GroupNonUniform, SubgroupBallotKHR]>;
defm SubgroupMaxSize : BuiltInOperand<37, 0, 0, [], [Kernel]>;
defm NumSubgroups : BuiltInOperand<38, 0, 0, [], [Kernel, GroupNonUniform]>;
defm NumEnqueuedSubgroups : BuiltInOperand<39, 0, 0, [], [Kernel]>;
defm SubgroupId : BuiltInOperand<40, 0, 0, [], [Kernel, GroupNonUniform]>;
defm SubgroupLocalInvocationId : BuiltInOperand<41, 0, 0, [], [Kernel, GroupNonUniform, SubgroupBallotKHR]>;
defm VertexIndex : BuiltInOperand<42, 0, 0, [], [Shader]>;
defm InstanceIndex : BuiltInOperand<43, 0, 0, [], [Shader]>;
defm SubgroupEqMask : BuiltInOperand<4416, 0, 0, [], [SubgroupBallotKHR, GroupNonUniformBallot]>;
defm SubgroupGeMask : BuiltInOperand<4417, 0, 0, [], [SubgroupBallotKHR, GroupNonUniformBallot]>;
defm SubgroupGtMask : BuiltInOperand<4418, 0, 0, [], [SubgroupBallotKHR, GroupNonUniformBallot]>;
defm SubgroupLeMask : BuiltInOperand<4419, 0, 0, [], [SubgroupBallotKHR, GroupNonUniformBallot]>;
defm SubgroupLtMask : BuiltInOperand<4420, 0, 0, [], [SubgroupBallotKHR, GroupNonUniformBallot]>;
defm BaseVertex : BuiltInOperand<4424, 0, 0, [], [DrawParameters]>;
defm BaseInstance : BuiltInOperand<4425, 0, 0, [], [DrawParameters]>;
defm DrawIndex : BuiltInOperand<4426, 0, 0, [], [DrawParameters, MeshShadingNV]>;
defm PrimitiveShadingRateKHR : BuiltInOperand<4432, 0, 0, [], [FragmentShadingRateKHR]>;
defm ShadingRateKHR : BuiltInOperand<4444, 0, 0, [], [FragmentShadingRateKHR]>;
defm DeviceIndex : BuiltInOperand<4438, 0, 0, [], [DeviceGroup]>;
defm ViewIndex : BuiltInOperand<4440, 0, 0, [], [MultiView]>;
defm BaryCoordNoPerspAMD : BuiltInOperand<4492, 0, 0, [], []>;
defm BaryCoordNoPerspCentroidAMD : BuiltInOperand<4493, 0, 0, [], []>;
defm BaryCoordNoPerspSampleAMD : BuiltInOperand<4494, 0, 0, [], []>;
defm BaryCoordSmoothAMD : BuiltInOperand<4495, 0, 0, [], []>;
defm BaryCoordSmoothCentroid : BuiltInOperand<4496, 0, 0, [], []>;
defm BaryCoordSmoothSample : BuiltInOperand<4497, 0, 0, [], []>;
defm BaryCoordPullModel : BuiltInOperand<4498, 0, 0, [], []>;
defm FragStencilRefEXT : BuiltInOperand<5014, 0, 0, [], [StencilExportEXT]>;
defm ViewportMaskNV : BuiltInOperand<5253, 0, 0, [], [ShaderViewportMaskNV, MeshShadingNV]>;
defm SecondaryPositionNV : BuiltInOperand<5257, 0, 0, [], [ShaderStereoViewNV]>;
defm SecondaryViewportMaskNV : BuiltInOperand<5258, 0, 0, [], [ShaderStereoViewNV]>;
defm PositionPerViewNV : BuiltInOperand<5261, 0, 0, [], [PerViewAttributesNV, MeshShadingNV]>;
defm ViewportMaskPerViewNV : BuiltInOperand<5262, 0, 0, [], [PerViewAttributesNV, MeshShadingNV]>;
defm FullyCoveredEXT : BuiltInOperand<5264, 0, 0, [], [FragmentFullyCoveredEXT]>;
defm TaskCountNV : BuiltInOperand<5274, 0, 0, [], [MeshShadingNV]>;
defm PrimitiveCountNV : BuiltInOperand<5275, 0, 0, [], [MeshShadingNV]>;
defm PrimitiveIndicesNV : BuiltInOperand<5276, 0, 0, [], [MeshShadingNV]>;
defm ClipDistancePerViewNV : BuiltInOperand<5277, 0, 0, [], [MeshShadingNV]>;
defm CullDistancePerViewNV : BuiltInOperand<5278, 0, 0, [], [MeshShadingNV]>;
defm LayerPerViewNV : BuiltInOperand<5279, 0, 0, [], [MeshShadingNV]>;
defm MeshViewCountNV : BuiltInOperand<5280, 0, 0, [], [MeshShadingNV]>;
defm MeshViewIndices : BuiltInOperand<5281, 0, 0, [], [MeshShadingNV]>;
defm BaryCoordKHR : BuiltInOperand<5286, 0, 0, [SPV_KHR_fragment_shader_barycentric], [FragmentBarycentricKHR]>;
defm BaryCoordNoPerspKHR : BuiltInOperand<5287, 0, 0, [SPV_KHR_fragment_shader_barycentric], [FragmentBarycentricKHR]>;
// NV aliases keep their names recognized. Requirements are looked up by value,
// so they come from the KHR records above.
defm BaryCoordNV : BuiltInOperand<5286, 0, 0, [], []>;
defm BaryCoordNoPerspNV : BuiltInOperand<5287, 0, 0, [], []>;
defm FragSizeEXT : BuiltInOperand<5292, 0, 0, [], [FragmentDensityEXT]>;
defm FragInvocationCountEXT : BuiltInOperand<5293, 0, 0, [], [FragmentDensityEXT]>;
defm LaunchIdNV : BuiltInOperand<5319, 0, 0, [], [RayTracingNV]>;
defm LaunchSizeNV : BuiltInOperand<5320, 0, 0, [], [RayTracingNV]>;
defm WorldRayOriginNV : BuiltInOperand<5321, 0, 0, [], [RayTracingNV]>;
defm WorldRayDirectionNV : BuiltInOperand<5322, 0, 0, [], [RayTracingNV]>;
defm ObjectRayOriginNV : BuiltInOperand<5323, 0, 0, [], [RayTracingNV]>;
defm ObjectRayDirectionNV : BuiltInOperand<5324, 0, 0, [], [RayTracingNV]>;
defm RayTminNV : BuiltInOperand<5325, 0, 0, [], [RayTracingNV]>;
defm RayTmaxNV : BuiltInOperand<5326, 0, 0, [], [RayTracingNV]>;
defm InstanceCustomIndexNV : BuiltInOperand<5327, 0, 0, [], [RayTracingNV]>;
defm ObjectToWorldNV : BuiltInOperand<5330, 0, 0, [], [RayTracingNV]>;
defm WorldToObjectNV : BuiltInOperand<5331, 0, 0, [], [RayTracingNV]>;
defm HitTNV : BuiltInOperand<5332, 0, 0, [], [RayTracingNV]>;
defm HitKindNV : BuiltInOperand<5333, 0, 0, [], [RayTracingNV]>;
defm IncomingRayFlagsNV : BuiltInOperand<5351, 0, 0, [], [RayTracingNV]>;
defm DeviceBarrierExecutionValidINTEL : BuiltInOperand<6186, 0, 0, [SPV_INTEL_device_barrier], [DeviceBarrierINTEL]>;
// Old name, kept so __spirv_BuiltInDeviceBarrierValidINTEL is still recognized.
// Requirements are looked up by value, so they come from the record above.
defm DeviceBarrierValidINTEL : BuiltInOperand<6186, 0, 0, [], []>;

//===----------------------------------------------------------------------===//
// Multiclass used to define SelectionControl enum values and at the same time
// SymbolicOperand entries with string mnemonics.
//===----------------------------------------------------------------------===//

def SelectionControl : GenericEnum, Operand<i32> {
  let FilterClass = "SelectionControl";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class SelectionControl<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass SelectionControlOperand<bits<32> value> {
  def : SelectionControl<NAME, value>;
  defm : SymbolicOperandWithRequirements<SelectionControlOperand, value, NAME,
                                         0, 0, [], [], []>;
}

defm None : SelectionControlOperand<0x0>;
defm Flatten : SelectionControlOperand<0x1>;
defm DontFlatten : SelectionControlOperand<0x2>;

//===----------------------------------------------------------------------===//
// Multiclass used to define LoopControl enum values and at the same time
// SymbolicOperand entries with string mnemonics.
//===----------------------------------------------------------------------===//

def LoopControl : GenericEnum, Operand<i32> {
  let FilterClass = "LoopControl";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class LoopControl<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass LoopControlOperand<bits<32> value> {
  def : LoopControl<NAME, value>;
  defm : SymbolicOperandWithRequirements<LoopControlOperand, value, NAME, 0,
                                         0, [], [], []>;
}

defm None : LoopControlOperand<0x0>;
defm Unroll : LoopControlOperand<0x1>;
defm DontUnroll : LoopControlOperand<0x2>;
defm DependencyInfinite : LoopControlOperand<0x4>;
defm DependencyLength : LoopControlOperand<0x8>;
defm MinIterations : LoopControlOperand<0x10>;
defm MaxIterations : LoopControlOperand<0x20>;
defm IterationMultiple : LoopControlOperand<0x40>;
defm PeelCount : LoopControlOperand<0x80>;
defm PartialCount : LoopControlOperand<0x100>;

//===----------------------------------------------------------------------===//
// Multiclass used to define FunctionControl enum values and at the same time
// SymbolicOperand entries with string mnemonics.
//===----------------------------------------------------------------------===//

def FunctionControl : GenericEnum, Operand<i32> {
  let FilterClass = "FunctionControl";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class FunctionControl<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass FunctionControlOperand<bits<32> value> {
  def : FunctionControl<NAME, value>;
  defm : SymbolicOperandWithRequirements<FunctionControlOperand, value, NAME, 0,
                                         0, [], [], []>;
}

defm None : FunctionControlOperand<0x0>;
defm Inline : FunctionControlOperand<0x1>;
defm DontInline : FunctionControlOperand<0x2>;
defm Pure : FunctionControlOperand<0x4>;
defm Const : FunctionControlOperand<0x8>;
defm OptNoneEXT : FunctionControlOperand<0x10000>;

//===----------------------------------------------------------------------===//
// Multiclass used to define MemorySemantics enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def MemorySemantics : GenericEnum, Operand<i32> {
  let FilterClass = "MemorySemantics";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class MemorySemantics<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass MemorySemanticsOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : MemorySemantics<NAME, value>;
  defm : SymbolicOperandWithRequirements<MemorySemanticsOperand, value, NAME,
                                         minVersion, maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm None : MemorySemanticsOperand<0x0, 0, 0, [], []>;
defm Acquire : MemorySemanticsOperand<0x2, 0, 0, [], []>;
defm Release : MemorySemanticsOperand<0x4, 0, 0, [], []>;
defm AcquireRelease : MemorySemanticsOperand<0x8, 0, 0, [], []>;
defm SequentiallyConsistent : MemorySemanticsOperand<0x10, 0, 0, [], []>;
defm UniformMemory : MemorySemanticsOperand<0x40, 0, 0, [], [Shader]>;
defm SubgroupMemory : MemorySemanticsOperand<0x80, 0, 0, [], []>;
defm WorkgroupMemory : MemorySemanticsOperand<0x100, 0, 0, [], []>;
defm CrossWorkgroupMemory : MemorySemanticsOperand<0x200, 0, 0, [], []>;
defm AtomicCounterMemory : MemorySemanticsOperand<0x400, 0, 0, [], [AtomicStorage]>;
defm ImageMemory : MemorySemanticsOperand<0x800, 0, 0, [], []>;
defm OutputMemoryKHR : MemorySemanticsOperand<0x1000, 0, 0, [], [VulkanMemoryModelKHR]>;
defm MakeAvailableKHR : MemorySemanticsOperand<0x2000, 0, 0, [], [VulkanMemoryModelKHR]>;
defm MakeVisibleKHR : MemorySemanticsOperand<0x4000, 0, 0, [], [VulkanMemoryModelKHR]>;
defm Volatile : MemorySemanticsOperand<0x8000, 0, 0, [], [VulkanMemoryModelKHR]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define MemoryOperand enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def MemoryOperand : GenericEnum, Operand<i32> {
  let FilterClass = "MemoryOperand";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class MemoryOperand<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass MemoryOperandOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : MemoryOperand<NAME, value>;
  defm : SymbolicOperandWithRequirements<MemoryOperandOperand, value, NAME,
                                         minVersion, maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm None : MemoryOperandOperand<0x0, 0, 0, [], []>;
defm Volatile : MemoryOperandOperand<0x1, 0, 0, [], []>;
defm Aligned : MemoryOperandOperand<0x2, 0, 0, [], [Kernel]>;
defm Nontemporal : MemoryOperandOperand<0x4, 0, 0, [], []>;
defm MakePointerAvailableKHR : MemoryOperandOperand<0x8, 0, 0, [], [VulkanMemoryModelKHR]>;
defm MakePointerVisibleKHR : MemoryOperandOperand<0x10, 0, 0, [], [VulkanMemoryModelKHR]>;
defm NonPrivatePointerKHR : MemoryOperandOperand<0x20, 0, 0, [], [VulkanMemoryModelKHR]>;
defm AliasScopeINTELMask : MemoryOperandOperand<0x10000, 0, 0, [], [MemoryAccessAliasingINTEL]>;
defm NoAliasINTELMask : MemoryOperandOperand<0x20000, 0, 0, [], [MemoryAccessAliasingINTEL]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Scope enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def Scope : GenericEnum, Operand<i32> {
  let FilterClass = "Scope";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class Scope<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass ScopeOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : Scope<NAME, value>;
  defm : SymbolicOperandWithRequirements<ScopeOperand, value, NAME, minVersion,
                                         maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm CrossDevice : ScopeOperand<0, 0, 0, [], []>;
defm Device : ScopeOperand<1, 0, 0, [], []>;
defm Workgroup : ScopeOperand<2, 0, 0, [], []>;
defm Subgroup : ScopeOperand<3, 0, 0, [], []>;
defm Invocation : ScopeOperand<4, 0, 0, [], []>;
defm QueueFamilyKHR : ScopeOperand<5, 0, 0, [], [VulkanMemoryModelKHR]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define GroupOperation enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def GroupOperation : GenericEnum, Operand<i32> {
  let FilterClass = "GroupOperation";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class GroupOperation<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass GroupOperationOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def NAME : GroupOperation<NAME, value>;
  defm : SymbolicOperandWithRequirements<GroupOperationOperand, value, NAME,
                                         minVersion, maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm Reduce : GroupOperationOperand<0, 0, 0, [], [Kernel, GroupNonUniformArithmetic, GroupNonUniformBallot]>;
defm InclusiveScan : GroupOperationOperand<1, 0, 0, [], [Kernel, GroupNonUniformArithmetic, GroupNonUniformBallot]>;
defm ExclusiveScan : GroupOperationOperand<2, 0, 0, [], [Kernel, GroupNonUniformArithmetic, GroupNonUniformBallot]>;
defm ClusteredReduce : GroupOperationOperand<3, 0, 0, [], [GroupNonUniformClustered]>;
defm PartitionedReduceNV : GroupOperationOperand<6, 0, 0, [], [GroupNonUniformPartitionedNV]>;
defm PartitionedInclusiveScanNV : GroupOperationOperand<7, 0, 0, [], [GroupNonUniformPartitionedNV]>;
defm PartitionedExclusiveScanNV : GroupOperationOperand<8, 0, 0, [], [GroupNonUniformPartitionedNV]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define KernelEnqueueFlags enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def KernelEnqueueFlags : GenericEnum, Operand<i32> {
  let FilterClass = "KernelEnqueueFlags";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class KernelEnqueueFlags<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass KernelEnqueueFlagsOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : KernelEnqueueFlags<NAME, value>;
  defm : SymbolicOperandWithRequirements<KernelEnqueueFlagsOperand, value, NAME,
                                         minVersion, maxVersion, reqExtensions,
                                         reqCapabilities, []>;
}

defm NoWait : KernelEnqueueFlagsOperand<0, 0, 0, [], [Kernel]>;
defm WaitKernel : KernelEnqueueFlagsOperand<1, 0, 0, [], [Kernel]>;
defm WaitWorkGroup : KernelEnqueueFlagsOperand<2, 0, 0, [], [Kernel]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define KernelProfilingInfo enum values and at the same time
// SymbolicOperand entries with string mnemonics, versioning, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def KernelProfilingInfo : GenericEnum, Operand<i32> {
  let FilterClass = "KernelProfilingInfo";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class KernelProfilingInfo<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass KernelProfilingInfoOperand<bits<32> value, bits<32> minVersion, bits<32> maxVersion, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : KernelProfilingInfo<NAME, value>;
  defm : SymbolicOperandWithRequirements<KernelProfilingInfoOperand, value,
                                         NAME, minVersion, maxVersion,
                                         reqExtensions, reqCapabilities, []>;
}

defm None : KernelProfilingInfoOperand<0x0, 0, 0, [], []>;
defm CmdExecTime : KernelProfilingInfoOperand<0x1, 0, 0, [], [Kernel]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Opcode enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//

def Opcode : GenericEnum, Operand<i32> {
  let FilterClass = "Opcode";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class Opcode<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass OpcodeOperand<bits<32> value> {
  def : Opcode<NAME, value>;
  defm : SymbolicOperandWithRequirements<OpcodeOperand, value, NAME, 0,
                                         0, [], [], []>;
}
// TODO: implement other mnemonics.
defm InBoundsAccessChain : OpcodeOperand<66>;
defm InBoundsPtrAccessChain : OpcodeOperand<70>;
defm UntypedInBoundsAccessChainKHR : OpcodeOperand<4420>;
defm UntypedInBoundsPtrAccessChainKHR : OpcodeOperand<4424>;
defm PtrCastToGeneric : OpcodeOperand<121>;
defm GenericCastToPtr : OpcodeOperand<122>;
defm GenericCastToPtrExplicit : OpcodeOperand<123>;
defm Bitcast : OpcodeOperand<124>;
defm ConvertPtrToU : OpcodeOperand<117>;
defm ConvertUToPtr : OpcodeOperand<120>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Cooperative Matrix Layout enum values and at the
// same time SymbolicOperand entries extensions and capabilities.
//===----------------------------------------------------------------------===//

def CooperativeMatrixLayout : GenericEnum, Operand<i32> {
  let FilterClass = "CooperativeMatrixLayout";
  let NameField = "Name";
  let ValueField = "Value";
}

class CooperativeMatrixLayout<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass CooperativeMatrixLayoutOperand<bits<32> value, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : CooperativeMatrixLayout<NAME, value>;
  defm : SymbolicOperandWithRequirements<CooperativeMatrixLayoutOperand, value,
                                         NAME, 0, 0, reqExtensions,
                                         reqCapabilities, []>;
}

defm RowMajorKHR : CooperativeMatrixLayoutOperand<0x0, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm ColumnMajorKHR : CooperativeMatrixLayoutOperand<0x1, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm PackedINTEL : CooperativeMatrixLayoutOperand<0x2, [SPV_INTEL_joint_matrix], [PackedCooperativeMatrixINTEL]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Cooperative Matrix Operands enum values and at the
// same time SymbolicOperand entries with string mnemonics, extensions and
// capabilities.
//===----------------------------------------------------------------------===//

def CooperativeMatrixOperands : GenericEnum, Operand<i32> {
  let FilterClass = "CooperativeMatrixOperands";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class CooperativeMatrixOperands<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass CooperativeMatrixOperandsOperand<bits<32> value, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : CooperativeMatrixOperands<NAME, value>;
  defm : SymbolicOperandWithRequirements<CooperativeMatrixOperandsOperand,
                                         value, NAME, 0, 0, reqExtensions,
                                         reqCapabilities, []>;
}

defm NoneKHR : CooperativeMatrixOperandsOperand<0x0, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm MatrixASignedComponentsKHR : CooperativeMatrixOperandsOperand<0x1, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm MatrixBSignedComponentsKHR : CooperativeMatrixOperandsOperand<0x2, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm MatrixCSignedComponentsKHR : CooperativeMatrixOperandsOperand<0x4, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm MatrixResultSignedComponentsKHR : CooperativeMatrixOperandsOperand<0x8, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm SaturatingAccumulationKHR : CooperativeMatrixOperandsOperand<0x10, [SPV_KHR_cooperative_matrix], [CooperativeMatrixKHR]>;
defm MatrixAAndBBFloat16ComponentsINTEL : CooperativeMatrixOperandsOperand<0x40, [SPV_INTEL_joint_matrix], [CooperativeMatrixBFloat16ComponentTypeINTEL]>;
defm MatrixCBFloat16ComponentsINTEL : CooperativeMatrixOperandsOperand<0x80, [SPV_INTEL_joint_matrix], [CooperativeMatrixBFloat16ComponentTypeINTEL]>;
defm MatrixResultBFloat16ComponentsINTEL : CooperativeMatrixOperandsOperand<0x100, [SPV_INTEL_joint_matrix], [CooperativeMatrixBFloat16ComponentTypeINTEL]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define SpecConstant Operands enum values and at the
// same time SymbolicOperand.
//===----------------------------------------------------------------------===//

def SpecConstantOpOperands : GenericEnum, Operand<i32> {
  let FilterClass = "SpecConstantOpOperands";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class SpecConstantOpOperands<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass SpecConstantOpOperandsOperand<bits<32> value, list<Extension> reqExtensions, list<Capability> reqCapabilities> {
  def : SpecConstantOpOperands<NAME, value>;
  defm : SymbolicOperandWithRequirements<SpecConstantOpOperandsOperand, value,
                                         NAME, 0, 0, reqExtensions,
                                         reqCapabilities, []>;
}

// Conversion
defm SConvert :  SpecConstantOpOperandsOperand<114, [], []>;
defm FConvert :  SpecConstantOpOperandsOperand<115, [], []>;
defm ConvertFToS :  SpecConstantOpOperandsOperand<110, [], [Kernel]>;
defm ConvertSToF :  SpecConstantOpOperandsOperand<111, [], [Kernel]>;
defm ConvertFToU :  SpecConstantOpOperandsOperand<109, [], [Kernel]>;
defm ConvertUToF :  SpecConstantOpOperandsOperand<112, [], [Kernel]>;
defm UConvert :  SpecConstantOpOperandsOperand<113, [], [Kernel]>;
defm ConvertPtrToU :  SpecConstantOpOperandsOperand<117, [], [Kernel]>;
defm ConvertUToPtr :  SpecConstantOpOperandsOperand<120, [], [Kernel]>;
defm GenericCastToPtr :  SpecConstantOpOperandsOperand<122, [], [Kernel]>;
defm PtrCastToGeneric :  SpecConstantOpOperandsOperand<121, [], [Kernel]>;
defm Bitcast :  SpecConstantOpOperandsOperand<124, [], []>;
defm QuantizeToF16 :  SpecConstantOpOperandsOperand<116, [], [Shader]>;
// Arithmetic
defm SNegate :  SpecConstantOpOperandsOperand<126, [], []>;
defm Not :  SpecConstantOpOperandsOperand<200, [], []>;
defm IAdd :  SpecConstantOpOperandsOperand<128, [], []>;
defm ISub :  SpecConstantOpOperandsOperand<130, [], []>;
defm IMul :  SpecConstantOpOperandsOperand<132, [], []>;
defm UDiv :  SpecConstantOpOperandsOperand<134, [], []>;
defm SDiv :  SpecConstantOpOperandsOperand<135, [], []>;
defm UMod :  SpecConstantOpOperandsOperand<137, [], []>;
defm SRem :  SpecConstantOpOperandsOperand<138, [], []>;
defm SMod :  SpecConstantOpOperandsOperand<139, [], []>;
defm ShiftRightLogical :  SpecConstantOpOperandsOperand<194, [], []>;
defm ShiftRightArithmetic :  SpecConstantOpOperandsOperand<195, [], []>;
defm ShiftLeftLogical :  SpecConstantOpOperandsOperand<196, [], []>;
defm BitwiseOr :  SpecConstantOpOperandsOperand<197, [], []>;
defm BitwiseAnd :  SpecConstantOpOperandsOperand<199, [], []>;
defm BitwiseXor :  SpecConstantOpOperandsOperand<198, [], []>;
defm FNegate :  SpecConstantOpOperandsOperand<127, [], [Kernel]>;
defm FAdd :  SpecConstantOpOperandsOperand<129, [], [Kernel]>;
defm FSub :  SpecConstantOpOperandsOperand<131, [], [Kernel]>;
defm FMul :  SpecConstantOpOperandsOperand<133, [], [Kernel]>;
defm FDiv :  SpecConstantOpOperandsOperand<136, [], [Kernel]>;
defm FRem :  SpecConstantOpOperandsOperand<140, [], [Kernel]>;
defm FMod :  SpecConstantOpOperandsOperand<141, [], [Kernel]>;
// Composite;
defm VectorShuffle :  SpecConstantOpOperandsOperand<79, [], []>;
defm CompositeExtract :  SpecConstantOpOperandsOperand<81, [], []>;
defm CompositeInsert :  SpecConstantOpOperandsOperand<82, [], []>;
// Logical;
defm LogicalOr :  SpecConstantOpOperandsOperand<166, [], []>;
defm LogicalAnd :  SpecConstantOpOperandsOperand<167, [], []>;
defm LogicalNot :  SpecConstantOpOperandsOperand<168, [], []>;
defm LogicalEqual :  SpecConstantOpOperandsOperand<164, [], []>;
defm LogicalNotEqual :  SpecConstantOpOperandsOperand<165, [], []>;
defm Select :  SpecConstantOpOperandsOperand<169, [], []>;
// Comparison;
defm IEqual :  SpecConstantOpOperandsOperand<170, [], []>;
defm INotEqual :  SpecConstantOpOperandsOperand<171, [], []>;
defm ULessThan :  SpecConstantOpOperandsOperand<176, [], []>;
defm SLessThan :  SpecConstantOpOperandsOperand<177, [], []>;
defm UGreaterThan :  SpecConstantOpOperandsOperand<172, [], []>;
defm SGreaterThan :  SpecConstantOpOperandsOperand<173, [], []>;
defm ULessThanEqual :  SpecConstantOpOperandsOperand<178, [], []>;
defm SLessThanEqual :  SpecConstantOpOperandsOperand<179, [], []>;
defm UGreaterThanEqual :  SpecConstantOpOperandsOperand<174, [], []>;
defm SGreaterThanEqual :  SpecConstantOpOperandsOperand<175, [], []>;
// Memory
defm AccessChain :  SpecConstantOpOperandsOperand<65, [], [Kernel]>;
defm InBoundsAccessChain :  SpecConstantOpOperandsOperand<66, [], [Kernel]>;
defm PtrAccessChain :  SpecConstantOpOperandsOperand<67, [], [Kernel]>;
defm InBoundsPtrAccessChain :  SpecConstantOpOperandsOperand<70, [], [Kernel]>;
defm UntypedAccessChainKHR :  SpecConstantOpOperandsOperand<4419, [SPV_KHR_untyped_pointers], [Kernel]>;
defm UntypedInBoundsAccessChainKHR :  SpecConstantOpOperandsOperand<4420, [SPV_KHR_untyped_pointers], [Kernel]>;
defm UntypedPtrAccessChainKHR :  SpecConstantOpOperandsOperand<4423, [SPV_KHR_untyped_pointers], [Kernel]>;
defm UntypedInBoundsPtrAccessChainKHR :  SpecConstantOpOperandsOperand<4424, [SPV_KHR_untyped_pointers], [Kernel]>;
defm CooperativeMatrixLengthKHR : SpecConstantOpOperandsOperand<4460, [], []>;

//===----------------------------------------------------------------------===//
// Multiclass used to define Matrix Multiply Accumulate Operands enum values and at the same time
// SymbolicOperand entries with string mnemonics and capabilities.
//===----------------------------------------------------------------------===//
def MatrixMultiplyAccumulateOperands : GenericEnum, Operand<i32> {
  let FilterClass = "MatrixMultiplyAccumulateOperands";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class MatrixMultiplyAccumulateOperands<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass  MatrixMultiplyAccumulateOperandsOperand<bits<32> value, list<Extension> reqExtensions> {
  def : MatrixMultiplyAccumulateOperands<NAME, value>;
  defm : SymbolicOperandWithRequirements<
             MatrixMultiplyAccumulateOperandsOperand, value, NAME, 0, 0,
             reqExtensions, [], []>;
}

defm None :  MatrixMultiplyAccumulateOperandsOperand<0x0, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixASignedComponentsINTEL :  MatrixMultiplyAccumulateOperandsOperand<0x1, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixBSignedComponentsINTEL :  MatrixMultiplyAccumulateOperandsOperand<0x2, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixCBFloat16INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x4, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixResultBFloat16INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x8, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixAPackedInt8INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x10, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixBPackedInt8INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x20, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixAPackedInt4INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x40, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixBPackedInt4INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x80, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixATF32INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x100, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixBTF32INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x200, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixAPackedFloat16INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x400, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixBPackedFloat16INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x800, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixAPackedBFloat16INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x1000, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;
defm MatrixBPackedBFloat16INTEL :  MatrixMultiplyAccumulateOperandsOperand<0x2000, [SPV_INTEL_subgroup_matrix_multiply_accumulate]>;

//===----------------------------------------------------------------------===//
// Multiclass used to define FPEncoding enum values and at the
// same time SymbolicOperand entries with extensions.
//===----------------------------------------------------------------------===//
def FPEncoding : GenericEnum, Operand<i32> {
  let FilterClass = "FPEncoding";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class FPEncoding<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass FPEncodingOperand<bits<32> value, list<Extension> reqExtensions>{
  def NAME : FPEncoding<NAME, value>;
  defm : SymbolicOperandWithRequirements<
             FPEncodingOperand, value, NAME, 0, 0,
             reqExtensions, [], []>;
}

defm BFloat16KHR : FPEncodingOperand<0, [SPV_KHR_bfloat16]>;
defm Float8E4M3EXT : FPEncodingOperand<4214, [SPV_EXT_float8]>;
defm Float8E5M2EXT : FPEncodingOperand<4215, [SPV_EXT_float8]>;

def PackedVectorFormats : GenericEnum, Operand<i32> {
  let FilterClass = "PackedVectorFormats";
  let NameField = "Name";
  let ValueField = "Value";
  let PrintMethod = !strconcat("printSymbolicOperand<OperandCategory::", FilterClass, "Operand>");
}

class PackedVectorFormats<string name, bits<32> value> {
  string Name = name;
  bits<32> Value = value;
}

multiclass PackedVectorFormatsOperand<bits<32> value, list<Extension> reqExtensions> {
  def NAME : BuiltIn<NAME, value>;
  defm : SymbolicOperandWithRequirements<PackedVectorFormatsOperand, value, NAME, 0, 0, reqExtensions, [], []>;
}

defm PackedVectorFormat4x8Bit : PackedVectorFormatsOperand<0, [SPV_KHR_integer_dot_product]>;
