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

  let extraClassDeclaration = [{
    static llvm::StringRef getSourceLanguageAttrName() { return "cir.lang"; }
    static llvm::StringRef getErrnoTBAAAttrName() { return "cir.errno_tbaa"; }
    static llvm::StringRef getTripleAttrName() { return "cir.triple"; }
    // TargetInfo::getABI(), e.g. "avx512" on x86 or "aapcs" on ARM.
    static llvm::StringRef getTargetABIAttrName() { return "cir.target_abi"; }
    // -fc++-abi override, if not present the target default is used.
    static llvm::StringRef getCXXABIAttrName() { return "cir.cxx_abi"; }
    static llvm::StringRef getSizeTypeWidthAttrName() { return "cir.size_type_width"; }
    static llvm::StringRef getIntTypeWidthAttrName() { return "cir.int_type_width"; }
    static llvm::StringRef getOptInfoAttrName() { return "cir.opt_info"; }
    static llvm::StringRef getPrintfConstStringsAttrName() {
      return "cir.printf.const_strings";
    }
    static llvm::StringRef getCalleeAttrName() { return "callee"; }
    static llvm::StringRef getCallingConvAttrName() { return "calling_conv"; }
    static llvm::StringRef getNoThrowAttrName() { return "nothrow"; }
    static llvm::StringRef getNoReturnAttrName() { return "noreturn"; }
    static llvm::StringRef getMemoryEffectsAttrName() { return "memory_effects"; }
    static llvm::StringRef getUwtableAttrName() { return "uwtable"; }
    static llvm::StringRef getFramePointerAttrName() { return "frame_pointer"; }
    static llvm::StringRef getVScaleRangeAttrName() { return "vscale_range"; }
    static llvm::StringRef getReturnsTwiceAttrName() { return "returns_twice"; }
    static llvm::StringRef getColdAttrName() { return "cold"; }
    static llvm::StringRef getHotAttrName() { return "hot"; }
    static llvm::StringRef getStrictFPAttrName() { return "strictfp"; }
    static llvm::StringRef getNoDuplicatesAttrName() { return "noduplicate"; }
    static llvm::StringRef getConvergentAttrName() { return "convergent"; }
    static llvm::StringRef getNoRecurseAttrName() { return "norecurse"; }
    static llvm::StringRef getMustProgressAttrName() { return "mustprogress"; }
    static llvm::StringRef getLikelyModuleLocalAttrName() {
      return "likely_module_local";
    }
    static llvm::StringRef getNoSanitizeAttrName() { return "cir.nosanitize"; }
    static llvm::StringRef getSYCLModuleIdAttrName() { return "sycl-module-id"; }
    static llvm::StringRef getDontCallErrorAttrName() { return "dontcall-error"; }
    static llvm::StringRef getDontCallWarnAttrName() { return "dontcall-warn"; }
    static llvm::StringRef getSrcLocAttrName() { return "cir.srcloc"; }
    static llvm::StringRef getTypeMetadataAttrName() {
      return "cir.type_metadata";
    }
    static llvm::StringRef getNoUnwindAttrName() { return "nounwind"; }
    static llvm::StringRef getWillReturnAttrName() { return "willreturn"; }
    static llvm::StringRef getModuleLevelAsmAttrName() { return "cir.module_asm"; }
    static llvm::StringRef getModuleFramePointerAttrName() { return "cir.frame_pointer"; }
    static llvm::StringRef getSanitizerMetadataAttrName() { return "cir.sanitizer_metadata"; }
    static llvm::StringRef getGlobalCtorsAttrName() { return "cir.global_ctors"; }
    static llvm::StringRef getGlobalDtorsAttrName() { return "cir.global_dtors"; }
    static llvm::StringRef getOffloadContainerAttrName() { return "cir.offload.container"; }
    static llvm::StringRef getOffloadKindAttrName() { return "cir.offload.kind"; }
    static llvm::StringRef getOperandSegmentSizesAttrName() { return "operandSegmentSizes"; }
    static llvm::StringRef getNoCallerSavedRegsAttrName() { return "no_caller_saved_registers"; }
    static llvm::StringRef getNoCallbackAttrName() { return "nocallback"; }
    static llvm::StringRef getAllocSizeAttrName() { return "allocsize"; }
    static llvm::StringRef getOptimizeForSizeAttrName() { return "optsize"; }
    static llvm::StringRef getMinSizeAttrName() { return "minsize"; }
    static llvm::StringRef getOptNoneAttrName() { return "optnone"; }
    static llvm::StringRef getNakedAttrName() { return "naked"; }
    static llvm::StringRef getAArch64PStateSMEnabledAttrName() {
      return "aarch64_pstate_sm_enabled";
    }
    static llvm::StringRef getAArch64PStateSMBodyAttrName() {
      return "aarch64_pstate_sm_body";
    }
    static llvm::StringRef getAArch64PStateSMCompatibleAttrName() {
      return "aarch64_pstate_sm_compatible";
    }
    static llvm::StringRef getAArch64ZAStateAgnosticAttrName() {
      return "aarch64_za_state_agnostic";
    }
    static llvm::StringRef getAArch64NewZAAttrName() {
      return "aarch64_new_za";
    }
    static llvm::StringRef getAArch64NewZT0AttrName() {
      return "aarch64_new_zt0";
    }
    static llvm::StringRef getAArch64InZAAttrName() {
      return "aarch64_in_za";
    }
    static llvm::StringRef getAArch64OutZAAttrName() {
      return "aarch64_out_za";
    }
    static llvm::StringRef getAArch64InOutZAAttrName() {
      return "aarch64_inout_za";
    }
    static llvm::StringRef getAArch64PreservesZAAttrName() {
      return "aarch64_preserves_za";
    }
    static llvm::StringRef getAArch64InZT0AttrName() {
      return "aarch64_in_zt0";
    }
    static llvm::StringRef getAArch64OutZT0AttrName() {
      return "aarch64_out_zt0";
    }
    static llvm::StringRef getAArch64InOutZT0AttrName() {
      return "aarch64_inout_zt0";
    }
    static llvm::StringRef getAArch64PreservesZT0AttrName() {
      return "aarch64_preserves_zt0";
    }
    // Note: we have to name this with the underscore instead of the dash like
    // traditional LLVM-IR does, because the LLVM-IR-Dialect doesn't have a way
    // of forming names with a dash instead of underscore in its auto-generated
    // names. TGLexer.cpp(from tablegen) only allows tablegen-names
    // of a [a-zA-Z0-9_] character regex(numbers only if not first), so there is
    // no way to get an underscore into this, even with escaping.
    static llvm::StringRef getModularFormatAttrName() { return "modular_format"; }
    // NoBuiltins means "don't put builtins into my body", whereas "nobuiltin"
    // means "I'm not a builtin, so don't replace me".  This is a subtle
    // difference, but one that reflects Classic Codegen.
    static llvm::StringRef getNoBuiltinsAttrName() { return "nobuiltins"; }
    static llvm::StringRef getNoBuiltinAttrName() { return "nobuiltin"; }
    static llvm::StringRef getBuiltinAttrName() { return "builtin"; }
    static llvm::StringRef getTrapFuncNameAttrName() { return "trap_func_name"; }
    static llvm::StringRef getZeroCallUsedRegsAttrName() { return "zero_call_used_regs"; }
    static llvm::StringRef getSaveRegParamsAttrName() { return "save_reg_params"; }
    // Marks a runtime library function (classic codegen's
    // CreateRuntimeFunction). Unlike every other function, it does not get the
    // TU-wide default function attributes recorded in
    // #cir.lowering_options.
    static llvm::StringRef getRuntimeFuncAttrName() { return "runtime_func"; }
    static llvm::StringRef getDefaultFuncAttrsAttrName() { return "default_func_attrs"; }
    static llvm::StringRef getUniformWorkGroupSizeAttrName() { return "uniform_work_group_size"; }
    static llvm::StringRef getMaxWorkGroupSizeAttrName() { return "cir.max_work_group_size"; }
    static llvm::StringRef getResAttrsAttrName() { return "res_attrs"; }
    static llvm::StringRef getArgAttrsAttrName() { return "arg_attrs"; }
    static llvm::StringRef getRecordLayoutsAttrName() { return "cir.record_layouts"; }
    static llvm::StringRef getTargetCPUAttrName() { return "cir.target-cpu"; }
    static llvm::StringRef getTuneCPUAttrName() { return "cir.tune-cpu"; }
    static llvm::StringRef getTargetFeaturesAttrName() { return "cir.target-features"; }
    static llvm::StringRef getPartitionAttrName() { return "partition"; }
    static llvm::StringRef getAMDGPUFlatWorkGroupSizeAttrName() { return "cir.amdgpu-flat-work-group-size"; }
    static llvm::StringRef getAMDGPUWavesPerEUAttrName() { return "cir.amdgpu-waves-per-eu"; }
    static llvm::StringRef getAMDGPUNumSGPRAttrName() { return "cir.amdgpu-num-sgpr"; }
    static llvm::StringRef getAMDGPUNumVGPRAttrName() { return "cir.amdgpu-num-vgpr"; }
    static llvm::StringRef getAMDGPUMaxNumWorkGroupsAttrName() { return "cir.amdgpu-max-num-workgroups"; }
    static llvm::StringRef getAMDGPUClusterDimsAttrName() { return "cir.amdgpu-cluster-dims"; }
    static llvm::StringRef getAMDGPUIEEEAttrName() { return "cir.amdgpu-ieee"; }
    static llvm::StringRef getAMDGPUExpandWaitcntProfilingAttrName() { return "cir.amdgpu-expand-waitcnt-profiling"; }
    // Raw bytes of the device-side fat binary, read by CIRGen so LoweringPrepare
    // can build the runtime-registration globals without doing file I/O.
    static llvm::StringRef getCUDADeviceBinaryAttrName() { return "cir.cu.device_binary"; }
    // #cir.cu.offload_entry attributes, emitted after the globals they refer to.
    static llvm::StringRef getCUDAOffloadEntriesAttrName() { return "cir.cu.offload_entries"; }
    // Mangled symbol name of the C++20 named-module initializer function,
    // precomputed by CIRGen so later passes don't need a live ASTContext.
    static llvm::StringRef getCXXModuleInitFnNameAttrName() { return "cir.cxx_module_init_fn_name"; }
    // The initializer functions of the C++20 named modules this translation
    // unit imports, as #cir.cxx_module_init attributes in the order the global
    // init function calls them, precomputed by CIRGen for the same reason.
    static llvm::StringRef getCXXModuleImportedInitsAttrName() { return "cir.cxx_module_imported_inits"; }
    // LangOptions and CodeGenOptions facts that post-CIRGen lowering
    // consumes, serialized by CIRGen so a reloaded .cir module is
    // self-describing without a live clang::LangOptions or
    // clang::CodeGenOptions. See #cir.lowering_options.
    static llvm::StringRef getLoweringOptionsAttrName() { return "cir.lowering_options"; }
    // Platform SDK version from -target-sdk-version, as printed by
    // llvm::VersionTuple (e.g. "12.3"). Absent when none was given.
    static llvm::StringRef getSDKVersionAttrName() { return "cir.sdk_version"; }
    // Hash of the -cuid compilation unit ID. Absent when no CUID was given.
    static llvm::StringRef getCUIDHashAttrName() { return "cir.cuid_hash"; }
    static llvm::StringRef getTailCallKindAttrName() { return "tail_call_kind"; }
    static llvm::StringRef getCatchCopyThunkAttrName() { return "cir.eh.catch_copy_thunk"; }

    static llvm::StringRef getAMDGPUCodeObjectVersionAttrName() { return "cir.amdhsa_code_object_version"; }
    static llvm::StringRef getAMDGPUPrintfKindAttrName() { return "cir.amdgpu_printf_kind"; }
    static llvm::StringRef getAMDGPUXnackAttrName() { return "cir.amdgpu_xnack"; }
    static llvm::StringRef getAMDGPUSramEccAttrName() { return "cir.amdgpu_sramecc"; }
    static llvm::StringRef getAMDGPUNoFineGrainedMemoryAttrName() { return "cir.amdgpu_no_fine_grained_memory"; }
    static llvm::StringRef getAMDGPUNoRemoteMemoryAttrName() { return "cir.amdgpu_no_remote_memory"; }
    static llvm::StringRef getAMDGPUIgnoreDenormalModeAttrName() { return "cir.amdgpu_ignore_denormal_mode"; }
    static llvm::StringRef getAMDGPURawAtomicAttrName() { return "cir.amdgpu_raw_atomic"; }
    static llvm::StringRef getAMDGPUNoPrivateAddrSpaceAttrName() { return "cir.amdgpu_no_private_addrspace"; }
    static llvm::StringRef getOpenCLKernelArgMetadataAttrName() { return "cir.cl.kernel_arg_metadata"; }
    static llvm::StringRef getOpenCLKernelExecutionMetadataAttrName() { return "cir.cl.kernel_execution_metadata"; }
    static llvm::StringRef getOpenCLVersionAttrName() { return "cir.cl.version"; }
    static llvm::StringRef getOpenCLCXXVersionAttrName() { return "cir.cl.cxx.version"; }
    static llvm::StringRef getOpenCLSPIRVersionAttrName() { return "cir.cl.spir.version"; }
    static llvm::StringRef getDefaultTlsModelAttrName() { return "cir.default_tls_model"; }
    static llvm::StringRef getS390xVisibleVectorABIAttrName() { return "cir.s390x_visible_vector_abi"; }

    mlir::Type parseType(mlir::DialectAsmParser &parser) const override;
    void printType(mlir::Type type,
                   mlir::DialectAsmPrinter &printer) const override;
  }];
}

#endif // CLANG_CIR_DIALECT_IR_CIRDIALECT_TD
