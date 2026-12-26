//===---- CIRCUDAAttrs.td - CIR dialect attrs for CUDA -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the CIR dialect attributes for CUDA.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRCUDAATTRS_TD
#define CLANG_CIR_DIALECT_IR_CIRCUDAATTRS_TD

//===----------------------------------------------------------------------===//
// CUDAKernelNameAttr
//===----------------------------------------------------------------------===//

def CIR_CUDAKernelNameAttr : CIR_Attr<"CUDAKernelName", "cu.kernel_name"> {
  let summary = "Device-side function name for this stub.";
  let description =
  [{
    This attribute is attached to function definitions and records the
    mangled name of the kernel function used on the device.

    In CUDA, global functions (kernels) are processed differently for host
    and device. On host, Clang generates device stubs; on device, they are
    treated as normal functions. As they probably have different mangled
    names, we must record the corresponding device-side name for a stub.
    Preserving the device-side kernel name is crucial for performing its
    respective function runtime registration on the host.

    In HIP, the kernel is identified on the host by a separate handle global,
    which `handle` refers to. Otherwise the stub itself is the handle.
  }];

  let parameters = (ins "mlir::StringAttr":$kernel_name,
                        OptionalParameter<"mlir::FlatSymbolRefAttr">:$handle);
  let assemblyFormat = "`<` $kernel_name (`,` `handle` `=` $handle^)? `>`";
  let canHaveIllegalCXXABIType = 0;
}

def CIR_CUDAExternallyInitializedAttr : CIR_Attr<"CUDAExternallyInitialized",
                                             "cu.externally_initialized"> {
  let summary = "The marked variable is externally initialized.";
  let description =
  [{
    CUDA __device__ and __constant__ variables, along with surface and
    textures, might be initialized by host, hence "externally initialized".
    Therefore they must be emitted even if they are not referenced.

    The attribute corresponds to the attribute on LLVM with the same name.
  }];
  let canHaveIllegalCXXABIType = 0;
}
// No wrapper attribute: the kind is only ever printed by
// CIR_CUDAVarRegistrationInfoAttr's own assembly format.
def CIR_CUDADeviceVarKind : CIR_I32Enum<"CUDADeviceVarKind",
    "CUDA device variable kind", [
  I32EnumCase<"Variable", 0>,
  I32EnumCase<"Surface", 1>,   // Future
  I32EnumCase<"Texture", 2>,   // Future
]>;

// Attribute carrying device variable registration flags
def CIR_CUDAVarRegistrationInfoAttr : CIR_Attr<"CUDAVarRegistrationInfo", "cu.var_registration"> {
  let summary = "Device variable registration flags.";
  let parameters = (ins
    "std::string":$device_side_name,
    "CUDADeviceVarKind":$kind,
    // Note: isExtern is only exercisable once HIP managed variable support
    // lands. The only path to isExtern=true requires an extern __managed__
    // variable, which bypasses the external storage filter in
    // handleVarRegistration via hasAttr<HIPManagedAttr>().
    "bool":$isExtern,
    "bool":$isConstant,
    "bool":$isManaged,
    "int32_t":$surfTexType,
    "bool":$normalized
  );

  let hasCustomAssemblyFormat = 1;
}

//===----------------------------------------------------------------------===//
// CUDAOffloadEntryAttr
//===----------------------------------------------------------------------===//

def CIR_CUDAOffloadEntryAttr : CIR_Attr<"CUDAOffloadEntry", "cu.offload_entry"> {
  let summary = "Offloading entry for a kernel or device variable.";
  let description = [{
    A kernel or device variable that the host registers with the offloading
    runtime. Translation to LLVM IR emits it into the offloading entries
    section, which the linker wrapper walks to register each entry after
    device linking. Used for -fgpu-rdc.
  }];
  let parameters = (ins
    "uint16_t":$kind,
    "mlir::FlatSymbolRefAttr":$addr,
    "mlir::StringAttr":$name,
    "uint64_t":$size,
    "uint32_t":$flags,
    "uint64_t":$data,
    OptionalParameter<"mlir::FlatSymbolRefAttr">:$aux_addr
  );
  let assemblyFormat = "`<` struct(params) `>`";
  let canHaveIllegalCXXABIType = 0;
}

#endif // CLANG_CIR_DIALECT_IR_CIRCUDAATTRS_TD
