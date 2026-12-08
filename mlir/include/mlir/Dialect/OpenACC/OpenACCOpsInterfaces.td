//===-- OpenACCOpsInterfaces.td - OpenACC type interfaces ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef OPENACC_OPS_INTERFACES
#define OPENACC_OPS_INTERFACES

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def ComputeRegionOpInterface : OpInterface<"ComputeRegionOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for compute and loop construct operations.
  }];

  let methods = [
    InterfaceMethod<"Get alloca block", "::mlir::Block*", "getAllocaBlock",
      (ins), [{
        return &$_raw_op->getRegion(0).front();
      }]>,
  ];
}

def PartialEntityAccessOpInterface : OpInterface<"PartialEntityAccessOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for operations that access a partial entity such as
    field or array element access.
  }];

  let methods = [
    InterfaceMethod<"Get the base entity being accessed", "::mlir::Value",
      "getBaseEntity", (ins)>,
    InterfaceMethod<"Check if this is a complete view of the entity", "bool",
      "isCompleteView", (ins), [{
        return false;
      }]>,
  ];
}

def AddressOfGlobalOpInterface : OpInterface<"AddressOfGlobalOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for operations that compute the address of a global variable
    or symbol.
  }];

  let methods = [
    InterfaceMethod<"Get the symbol reference to the global", "::mlir::SymbolRefAttr",
      "getSymbol", (ins)>,
  ];
}

def GlobalVariableOpInterface : OpInterface<"GlobalVariableOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for operations that define global variables. This interface
    provides a uniform way to query properties of global variables across
    different dialects.
  }];

  let methods = [
    InterfaceMethod<"Check if the global variable is constant", "bool",
      "isConstant", (ins), [{
        return false;
      }]>,
    InterfaceMethod<"Check if the global variable has an initializer", "bool",
      "hasInitializer", (ins), [{
        return false;
      }]>,
    InterfaceMethod<"Get the initialization region (returns nullptr if none)",
      "::mlir::Region*", "getInitRegion", (ins)>,
    InterfaceMethod<"Check if the global variable is device data",
      "bool", "isDeviceAccessible", (ins), [{
        return false;
      }]>,
    InterfaceMethod<[{
        Check if the global variable is backed by memory that is residing in 
        the current device. This is a subset of `isDeviceAccessible`: memory
        that is accessible from the device but is physically shared with the
        host (and so may migrate on demand) is accessible but not in device 
        memory.
      }],
      "bool", "isInDeviceMemory", (ins), [{
        return ::mlir::cast<::mlir::acc::GlobalVariableOpInterface>(*$_raw_op)
            .isDeviceAccessible();
      }]>,
    InterfaceMethod<"Check if the global variable is compiler generated", "bool",
      "isCompilerGenerated", (ins), [{
        return false;
      }]>,
    InterfaceMethod<[{
        Check if the global variable has local linkage. This matches LLVM's
        `hasLocalLinkage`, which is true for private or internal linkage.
      }],
      "bool", "hasLocalLinkage", (ins), [{
        return false;
      }]>,
  ];
}

def IndirectGlobalAccessOpInterface : OpInterface<"IndirectGlobalAccessOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for operations that indirectly access global symbols.
    This interface provides a way to query which global symbols are referenced
    by an operation, which is useful for tracking dependencies and performing
    analysis on global variable usage.

    The symbolTable parameter is optional. If null, implementations will look up
    their own symbol table. This allows callers to pass a pre-existing symbol
    table for efficiency when querying multiple operations.
  }];

  let methods = [
    InterfaceMethod<"Get the symbols referenced by this operation",
      "void",
      "getReferencedSymbols",
      (ins "::llvm::SmallVectorImpl<::mlir::SymbolRefAttr>&":$symbols,
           "::mlir::SymbolTable *":$symbolTable)>,
  ];
}

def OutlineRematerializationOpInterface : OpInterface<"OutlineRematerializationOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for operations that are candidates for rematerialization
    during outlining. These operations produce synthetic types or values
    that cannot be passed as arguments to outlined regions and must be
    rematerialized inside the region instead.

    Operations implementing this interface are expected to be memory effect
    free. Their results are typically used for type construction or providing
    metadata (such as shape information for arrays).

    `isRematerializationCandidate` refines whether a particular operation
    instance participates in rematerialization; `isa<OutlineRematerializationOpInterface>`
    requires both a registered model and this predicate.
  }];

  let methods = [
    InterfaceMethod<"Returns whether this operation instance should be treated "
                      "as an outline rematerialization candidate.",
                      "bool", "isRematerializationCandidate", (ins),
                      /*methodBody=*/"return true;">,
  ];

  let extraClassOf = [{
    return $_op.isRematerializationCandidate();
  }];

  let verify = [{
    if (!::mlir::isMemoryEffectFree($_op))
      return $_op->emitOpError("must be memory effect free");
    return ::mlir::success();
  }];
}

def OutlineIdentityOperandOpInterface
    : OpInterface<"OutlineIdentityOperandOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for operations with an "identity" operand (e.g. FIR's
    dummy scope handle) that must never be duplicated, unlike operands
    handled by `OutlineRematerializationOpInterface`. When such an
    operation is sunk/cloned into an offload region and the operand would
    otherwise reference a value outside it, drop the operand instead of
    cloning it; implementations must preserve correctness some other way
    (e.g. FIR's dominance-based scope lookup fallback).
  }];

  let methods = [
    InterfaceMethod<"Drop any identity operands from this operation "
                      "instance that reference values defined outside its "
                      "containing region.",
                      "void", "dropOutlinedIdentityOperands", (ins), [{}]>,
  ];
}

def StoreLikeOpInterface : OpInterface<"StoreLikeOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    Names the bits an operation stores and the operands that receive them.
    The source is an SSA operand, one dereference of an operand or symbol,
    a symbol's address, or a source the operation cannot name.
  }];

  let methods = [
    InterfaceMethod<"Appends each value stored by this operation.",
      "void", "getStoredValues",
      (ins "::llvm::SmallVectorImpl<::mlir::acc::StoredValue> &":$stored)>,
  ];
}

def CallLikeOpInterface : OpInterface<"CallLikeOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An operation that calls a procedure. `isAddressNotCaptured` is true when
    this call receives `address` and cannot use the storage of `tracked`
    after it returns. The default is false: the address may be kept.
  }];

  let methods = [
    InterfaceMethod<[{
        Return true when this call receives `address` and cannot use the
        storage of `tracked` after it returns. `symbolTable`, when
        non-null, caches symbol lookups across repeated queries. If the
        caller may invalidate a symbol table, pass null.
      }],
      "bool", "isAddressNotCaptured",
      (ins "::mlir::Value":$tracked, "::mlir::Value":$address,
           "::mlir::SymbolTableCollection *":$symbolTable), [{
        return false;
      }]>,
  ];
}

def OffloadRegionOpInterface : OpInterface<"OffloadRegionOpInterface"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    An interface for operations whose regions are targets for offloading
    and outlining. Operations implementing this interface indicate that
    their regions will be extracted and compiled separately (e.g., as
    device kernels or outlined functions).
  }];

  let methods = [
    InterfaceMethod<"Get the offload region", "::mlir::Region&",
      "getOffloadRegion",
      (ins), [{
        return $_raw_op->getRegion(0);
      }]>,
  ];
}

#endif // OPENACC_OPS_INTERFACES
