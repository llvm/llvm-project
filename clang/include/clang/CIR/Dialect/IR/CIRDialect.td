//===- CIRDialect.td - CIR dialect -------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the CIR dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRDIALECT_TD
#define CLANG_CIR_DIALECT_IR_CIRDIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"

class CIR_NamedAttr<string attrName, bit isUnit = 0> {
  assert !and(!eq(!substr(NAME, 0, 4), "CIR_"),
              !eq(!substr(NAME, !sub(!size(NAME), 8)), "AttrName")),
         "CIR_NamedAttr def '" # NAME # "' must be named CIR_<Name>AttrName";
  // Strip the leading "CIR_" (4 chars) and trailing "AttrName" (8 chars).
  string CppName = !substr(NAME, 4, !sub(!size(NAME), 12));
  string AttrName = attrName;
  bit IsUnit = isUnit;
}

class CIR_NamedUnitAttr<string attrName>
    : CIR_NamedAttr<attrName, /*isUnit=*/1>;

defset list<CIR_NamedAttr> CIR_NamedAttrs = {
  def CIR_SourceLanguageAttrName : CIR_NamedAttr<"cir.lang">;
  def CIR_ErrnoTBAAAttrName : CIR_NamedAttr<"cir.errno_tbaa">;
  def CIR_TripleAttrName : CIR_NamedAttr<"cir.triple">;
  // TargetInfo::getABI(), e.g. "avx512" on x86 or "aapcs" on ARM.
  def CIR_TargetABIAttrName : CIR_NamedAttr<"cir.target_abi">;
  // -fc++-abi override, if not present the target default is used.
  def CIR_CXXABIAttrName : CIR_NamedAttr<"cir.cxx_abi">;
  def CIR_SizeTypeWidthAttrName : CIR_NamedAttr<"cir.size_type_width">;
  def CIR_IntTypeWidthAttrName : CIR_NamedAttr<"cir.int_type_width">;
  def CIR_OptInfoAttrName : CIR_NamedAttr<"cir.opt_info">;
  def CIR_PrintfConstStringsAttrName
      : CIR_NamedAttr<"cir.printf.const_strings">;
  def CIR_CalleeAttrName : CIR_NamedAttr<"callee">;
  def CIR_CallingConvAttrName : CIR_NamedAttr<"calling_conv">;
  def CIR_NoThrowAttrName : CIR_NamedUnitAttr<"nothrow">;
  def CIR_NoReturnAttrName : CIR_NamedUnitAttr<"noreturn">;
  def CIR_MemoryEffectsAttrName : CIR_NamedAttr<"memory_effects">;
  def CIR_UwtableAttrName : CIR_NamedAttr<"uwtable">;
  def CIR_FramePointerAttrName : CIR_NamedAttr<"frame_pointer">;
  def CIR_VScaleRangeAttrName : CIR_NamedAttr<"vscale_range">;
  def CIR_ReturnsTwiceAttrName : CIR_NamedUnitAttr<"returns_twice">;
  def CIR_ColdAttrName : CIR_NamedUnitAttr<"cold">;
  def CIR_HotAttrName : CIR_NamedUnitAttr<"hot">;
  def CIR_StrictFPAttrName : CIR_NamedUnitAttr<"strictfp">;
  def CIR_NoDuplicatesAttrName : CIR_NamedUnitAttr<"noduplicate">;
  def CIR_ConvergentAttrName : CIR_NamedUnitAttr<"convergent">;
  def CIR_NoRecurseAttrName : CIR_NamedUnitAttr<"norecurse">;
  def CIR_MustProgressAttrName : CIR_NamedUnitAttr<"mustprogress">;
  def CIR_LikelyModuleLocalAttrName : CIR_NamedUnitAttr<"likely_module_local">;
  def CIR_NoSanitizeAttrName : CIR_NamedUnitAttr<"cir.nosanitize">;
  def CIR_SYCLModuleIdAttrName : CIR_NamedAttr<"sycl-module-id">;
  def CIR_DontCallErrorAttrName : CIR_NamedAttr<"dontcall-error">;
  def CIR_DontCallWarnAttrName : CIR_NamedAttr<"dontcall-warn">;
  def CIR_SrcLocAttrName : CIR_NamedAttr<"cir.srcloc">;
  def CIR_TypeMetadataAttrName : CIR_NamedAttr<"cir.type_metadata">;
  def CIR_InternalTypeIdAttrName : CIR_NamedAttr<"cir.internal_type_id">;
  def CIR_VCallVisibilityAttrName : CIR_NamedAttr<"cir.vcall_visibility">;
  def CIR_VirtualFunctionElimAttrName
      : CIR_NamedAttr<"cir.virtual_function_elim">;
  def CIR_NoUnwindAttrName : CIR_NamedUnitAttr<"nounwind">;
  def CIR_WillReturnAttrName : CIR_NamedUnitAttr<"willreturn">;
  def CIR_ModuleLevelAsmAttrName : CIR_NamedAttr<"cir.module_asm">;
  def CIR_ModuleFramePointerAttrName : CIR_NamedAttr<"cir.frame_pointer">;
  def CIR_SanitizerMetadataAttrName : CIR_NamedAttr<"cir.sanitizer_metadata">;
  def CIR_GlobalCtorsAttrName : CIR_NamedAttr<"cir.global_ctors">;
  def CIR_GlobalDtorsAttrName : CIR_NamedAttr<"cir.global_dtors">;
  def CIR_OffloadContainerAttrName : CIR_NamedUnitAttr<"cir.offload.container">;
  def CIR_OffloadKindAttrName : CIR_NamedAttr<"cir.offload.kind">;
  def CIR_OffloadSourceNameAttrName
      : CIR_NamedAttr<"cir.offload.source_name">;
  def CIR_OffloadLinkedAttrName : CIR_NamedUnitAttr<"cir.offload.linked">;
  def CIR_OperandSegmentSizesAttrName : CIR_NamedAttr<"operandSegmentSizes">;
  def CIR_NoCallerSavedRegsAttrName
      : CIR_NamedUnitAttr<"no_caller_saved_registers">;
  def CIR_NoCallbackAttrName : CIR_NamedUnitAttr<"nocallback">;
  def CIR_AllocSizeAttrName : CIR_NamedAttr<"allocsize">;
  def CIR_OptimizeForSizeAttrName : CIR_NamedUnitAttr<"optsize">;
  def CIR_MinSizeAttrName : CIR_NamedUnitAttr<"minsize">;
  def CIR_OptNoneAttrName : CIR_NamedUnitAttr<"optnone">;
  def CIR_NakedAttrName : CIR_NamedUnitAttr<"naked">;
  def CIR_AArch64PStateSMEnabledAttrName
      : CIR_NamedUnitAttr<"aarch64_pstate_sm_enabled">;
  def CIR_AArch64PStateSMBodyAttrName
      : CIR_NamedUnitAttr<"aarch64_pstate_sm_body">;
  def CIR_AArch64PStateSMCompatibleAttrName
      : CIR_NamedUnitAttr<"aarch64_pstate_sm_compatible">;
  def CIR_AArch64ZAStateAgnosticAttrName
      : CIR_NamedUnitAttr<"aarch64_za_state_agnostic">;
  def CIR_AArch64NewZAAttrName : CIR_NamedUnitAttr<"aarch64_new_za">;
  def CIR_AArch64NewZT0AttrName : CIR_NamedUnitAttr<"aarch64_new_zt0">;
  def CIR_AArch64InZAAttrName : CIR_NamedUnitAttr<"aarch64_in_za">;
  def CIR_AArch64OutZAAttrName : CIR_NamedUnitAttr<"aarch64_out_za">;
  def CIR_AArch64InOutZAAttrName : CIR_NamedUnitAttr<"aarch64_inout_za">;
  def CIR_AArch64PreservesZAAttrName
      : CIR_NamedUnitAttr<"aarch64_preserves_za">;
  def CIR_AArch64InZT0AttrName : CIR_NamedUnitAttr<"aarch64_in_zt0">;
  def CIR_AArch64OutZT0AttrName : CIR_NamedUnitAttr<"aarch64_out_zt0">;
  def CIR_AArch64InOutZT0AttrName : CIR_NamedUnitAttr<"aarch64_inout_zt0">;
  def CIR_AArch64PreservesZT0AttrName
      : CIR_NamedUnitAttr<"aarch64_preserves_zt0">;
  // Note: we have to name this with the underscore instead of the dash like
  // traditional LLVM-IR does, because the LLVM-IR-Dialect doesn't have a way
  // of forming names with a dash instead of underscore in its auto-generated
  // names. TGLexer.cpp(from tablegen) only allows tablegen-names
  // of a [a-zA-Z0-9_] character regex(numbers only if not first), so there is
  // no way to get an underscore into this, even with escaping.
  def CIR_ModularFormatAttrName : CIR_NamedAttr<"modular_format">;
  // NoBuiltins means "don't put builtins into my body", whereas "nobuiltin"
  // means "I'm not a builtin, so don't replace me".  This is a subtle
  // difference, but one that reflects Classic Codegen.
  def CIR_NoBuiltinsAttrName : CIR_NamedAttr<"nobuiltins">;
  def CIR_NoBuiltinAttrName : CIR_NamedUnitAttr<"nobuiltin">;
  def CIR_BuiltinAttrName : CIR_NamedUnitAttr<"builtin">;
  def CIR_TrapFuncNameAttrName : CIR_NamedAttr<"trap_func_name">;
  def CIR_ZeroCallUsedRegsAttrName : CIR_NamedAttr<"zero_call_used_regs">;
  def CIR_SaveRegParamsAttrName : CIR_NamedUnitAttr<"save_reg_params">;
  // Marks a runtime library function (classic codegen's
  // CreateRuntimeFunction). Unlike every other function, it does not get the
  // TU-wide default function attributes recorded in
  // #cir.lowering_options.
  def CIR_RuntimeFuncAttrName : CIR_NamedUnitAttr<"runtime_func">;
  def CIR_DefaultFuncAttrsAttrName : CIR_NamedAttr<"default_func_attrs">;
  def CIR_UniformWorkGroupSizeAttrName
      : CIR_NamedUnitAttr<"uniform_work_group_size">;
  def CIR_MaxWorkGroupSizeAttrName : CIR_NamedAttr<"cir.max_work_group_size">;
  def CIR_ResAttrsAttrName : CIR_NamedAttr<"res_attrs">;
  def CIR_ArgAttrsAttrName : CIR_NamedAttr<"arg_attrs">;
  def CIR_RecordLayoutsAttrName : CIR_NamedAttr<"cir.record_layouts">;
  def CIR_TargetCPUAttrName : CIR_NamedAttr<"cir.target-cpu">;
  def CIR_TuneCPUAttrName : CIR_NamedAttr<"cir.tune-cpu">;
  def CIR_TargetFeaturesAttrName : CIR_NamedAttr<"cir.target-features">;
  def CIR_PartitionAttrName : CIR_NamedAttr<"partition">;
  def CIR_AMDGPUFlatWorkGroupSizeAttrName
      : CIR_NamedAttr<"cir.amdgpu-flat-work-group-size">;
  def CIR_AMDGPUWavesPerEUAttrName : CIR_NamedAttr<"cir.amdgpu-waves-per-eu">;
  def CIR_AMDGPUNumSGPRAttrName : CIR_NamedAttr<"cir.amdgpu-num-sgpr">;
  def CIR_AMDGPUNumVGPRAttrName : CIR_NamedAttr<"cir.amdgpu-num-vgpr">;
  def CIR_AMDGPUMaxNumWorkGroupsAttrName
      : CIR_NamedAttr<"cir.amdgpu-max-num-workgroups">;
  def CIR_AMDGPUClusterDimsAttrName : CIR_NamedAttr<"cir.amdgpu-cluster-dims">;
  def CIR_AMDGPUIEEEAttrName : CIR_NamedAttr<"cir.amdgpu-ieee">;
  def CIR_AMDGPUExpandWaitcntProfilingAttrName
      : CIR_NamedAttr<"cir.amdgpu-expand-waitcnt-profiling">;
  // Raw bytes of the device-side fat binary, read by CIRGen so LoweringPrepare
  // can build the runtime-registration globals without doing file I/O.
  def CIR_CUDADeviceBinaryAttrName : CIR_NamedAttr<"cir.cu.device_binary">;
  // #cir.cu.offload_entry attributes, emitted after the globals they refer to.
  def CIR_CUDAOffloadEntriesAttrName : CIR_NamedAttr<"cir.cu.offload_entries">;
  // Mangled symbol name of the C++20 named-module initializer function,
  // precomputed by CIRGen so later passes don't need a live ASTContext.
  def CIR_CXXModuleInitFnNameAttrName
      : CIR_NamedAttr<"cir.cxx_module_init_fn_name">;
  // The initializer functions of the C++20 named modules this translation
  // unit imports, as #cir.cxx_module_init attributes in the order the global
  // init function calls them, precomputed by CIRGen for the same reason.
  def CIR_CXXModuleImportedInitsAttrName
      : CIR_NamedAttr<"cir.cxx_module_imported_inits">;
  // LangOptions and CodeGenOptions facts that post-CIRGen lowering
  // consumes, serialized by CIRGen so a reloaded .cir module is
  // self-describing without a live clang::LangOptions or
  // clang::CodeGenOptions. See #cir.lowering_options.
  def CIR_LoweringOptionsAttrName : CIR_NamedAttr<"cir.lowering_options">;
  // Platform SDK version from -target-sdk-version, as printed by
  // llvm::VersionTuple (e.g. "12.3"). Absent when none was given.
  def CIR_SDKVersionAttrName : CIR_NamedAttr<"cir.sdk_version">;
  // Hash of the -cuid compilation unit ID. Absent when no CUID was given.
  def CIR_CUIDHashAttrName : CIR_NamedAttr<"cir.cuid_hash">;
  // #cir.code_model from -mcmodel. Absent when no (or an unrecognized) code
  // model was given.
  def CIR_CodeModelAttrName : CIR_NamedAttr<"cir.code_model">;
  // -mlarge-data-threshold. Only present for x86-64 medium and large code
  // models.
  def CIR_LargeDataThresholdAttrName
      : CIR_NamedAttr<"cir.large_data_threshold">;
  def CIR_TailCallKindAttrName : CIR_NamedAttr<"tail_call_kind">;
  def CIR_CatchCopyThunkAttrName
      : CIR_NamedUnitAttr<"cir.eh.catch_copy_thunk">;
  def CIR_AMDGPUCodeObjectVersionAttrName
      : CIR_NamedAttr<"cir.amdhsa_code_object_version">;
  def CIR_AMDGPUPrintfKindAttrName : CIR_NamedAttr<"cir.amdgpu_printf_kind">;
  def CIR_AMDGPUXnackAttrName : CIR_NamedAttr<"cir.amdgpu_xnack">;
  def CIR_AMDGPUSramEccAttrName : CIR_NamedAttr<"cir.amdgpu_sramecc">;
  def CIR_AMDGPUNoFineGrainedMemoryAttrName
      : CIR_NamedUnitAttr<"cir.amdgpu_no_fine_grained_memory">;
  def CIR_AMDGPUNoRemoteMemoryAttrName
      : CIR_NamedUnitAttr<"cir.amdgpu_no_remote_memory">;
  def CIR_AMDGPUIgnoreDenormalModeAttrName
      : CIR_NamedUnitAttr<"cir.amdgpu_ignore_denormal_mode">;
  def CIR_AMDGPURawAtomicAttrName : CIR_NamedUnitAttr<"cir.amdgpu_raw_atomic">;
  def CIR_AMDGPUNoPrivateAddrSpaceAttrName
      : CIR_NamedUnitAttr<"cir.amdgpu_no_private_addrspace">;
  def CIR_OpenCLKernelArgMetadataAttrName
      : CIR_NamedAttr<"cir.cl.kernel_arg_metadata">;
  def CIR_OpenCLVersionAttrName : CIR_NamedAttr<"cir.cl.version">;
  def CIR_OpenCLCXXVersionAttrName : CIR_NamedAttr<"cir.cl.cxx.version">;
  def CIR_OpenCLSPIRVersionAttrName : CIR_NamedAttr<"cir.cl.spir.version">;
  def CIR_DefaultTlsModelAttrName : CIR_NamedAttr<"cir.default_tls_model">;
  def CIR_S390xVisibleVectorABIAttrName
      : CIR_NamedUnitAttr<"cir.s390x_visible_vector_abi">;
}

// The unit attributes in CIR_NamedAttrs, as the cir::UnitAttrKind enum. Each
// case takes its value from its position among the unit attributes, and
// stringifies to the attribute name.
defvar CIR_UnitNamedAttrs = !filter(x, CIR_NamedAttrs, x.IsUnit);

foreach i = !range(!size(CIR_UnitNamedAttrs)) in
  def CIR_UnitAttrKind_#i : I32EnumCase<CIR_UnitNamedAttrs[i].CppName, i,
                                        CIR_UnitNamedAttrs[i].AttrName>;

def CIR_UnitAttrKind : I32Enum<"UnitAttrKind", "unit attribute kind",
    !foreach(i, !range(!size(CIR_UnitNamedAttrs)),
             !cast<I32EnumCase>("CIR_UnitAttrKind_" # i))> {
  let cppNamespace = "::cir";
}

def CIR_Dialect : Dialect {
  let name = "cir";
  let useStrictPropertiesInAssemblyFormat = 1;

  // A short one-line summary of our dialect.
  let summary = "A high-level dialect for analyzing and optimizing Clang "
                "supported languages";

  let cppNamespace = "::cir";
  let useDefaultOperationRegistration = 1;

  let hasAttributes = 1;
  let hasTypes = 1;
  let useDefaultTypePrinterParser = 0;

  let hasOperationAttrVerify = 1;
  let hasRegionArgAttrVerify = 1;
  let hasRegionResultAttrVerify = 1;

  // Enable constant materialization for the CIR dialect. This generates a
  // declaration for the cir::CIRDialect::materializeConstant function. This
  // hook is necessary for canonicalization to properly handle attributes
  // returned by fold methods, allowing them to be materialized as constant
  // operations in the IR.
  let hasConstantMaterializer = 1;

  let extraClassDeclaration = !interleave(
      !foreach(a, CIR_NamedAttrs,
               "    static llvm::StringRef get" # a.CppName #
               "AttrName() { return \"" # a.AttrName # "\"; }"),
      "\n") # "\n\n" # [{
    static llvm::StringRef getAttrName(UnitAttrKind kind) {
      return stringifyUnitAttrKind(kind);
    }

    mlir::Type parseType(mlir::DialectAsmParser &parser) const override;
    void printType(mlir::Type type,
                   mlir::DialectAsmPrinter &printer) const override;
  }];
}

#endif // CLANG_CIR_DIALECT_IR_CIRDIALECT_TD
