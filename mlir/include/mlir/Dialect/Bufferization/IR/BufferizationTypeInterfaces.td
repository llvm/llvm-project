//===- BufferizationTypeInterfaces.td - Type Interfaces ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is the definition file for type interfaces used in Bufferization.
//
//===----------------------------------------------------------------------===//

#ifndef BUFFERIZATION_TYPE_INTERFACES
#define BUFFERIZATION_TYPE_INTERFACES

include "mlir/IR/OpBase.td"

def Bufferization_TensorLikeTypeInterface
    : TypeInterface<"TensorLikeType"> {
  let cppNamespace = "::mlir::bufferization";
  let description = [{
    Indicates that this type is a tensor type (similarly to a MLIR builtin
    tensor) for bufferization purposes.

    `isTensorLike` refines whether a particular instance of the type is
    tensor-like; `isa<TensorLikeType>` requires both a registered model and
    this predicate.
  }];

  let methods = [
    InterfaceMethod<[{
        Returns whether a BufferLike type is compatible to this TensorLike type.
        The BufferLike type is assumed to be created by unknown type converter.
      }],
      /*retTy=*/"::mlir::LogicalResult",
      /*methodName=*/"verifyCompatibleBufferType",
      /*args=*/(ins
        "::mlir::bufferization::BufferLikeType":$bufferType,
        "::llvm::function_ref<::mlir::InFlightDiagnostic()>":$emitError)
    >,
    InterfaceMethod<[{
        Returns whether this instance of the type is a tensor type for
        bufferization purposes. A type overrides this when only some of its
        instances are, for example when that depends on its parameters.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isTensorLike",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return true;"
    >
  ];

  let extraClassOf = [{
    return $_type.isTensorLike();
  }];
}

def Bufferization_BufferLikeTypeInterface
    : TypeInterface<"BufferLikeType"> {
  let cppNamespace = "::mlir::bufferization";
  let description = [{
    Indicates that this type is a buffer type (similarly to a MLIR builtin
    memref) for bufferization purposes.

    `isBufferLike` refines whether a particular instance of the type is
    buffer-like; `isa<BufferLikeType>` requires both a registered model and
    this predicate.
  }];

  let methods = [
    InterfaceMethod<[{
        Builds an `index` identifying the allocation that `buffer`, a value of
        this type, belongs to. For two buffers that are both alive (not yet
        deallocated), of this type or of any other buffer type, the values
        built are equal if and only if both belong to the same allocation.
        Fails if this type builds no such value, which is the default.
      }],
      /*retTy=*/"::mlir::FailureOr<::mlir::Value>",
      /*methodName=*/"getAllocationIdentity",
      /*args=*/(ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
                    "::mlir::Value":$buffer),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return ::mlir::failure();"
    >,
    InterfaceMethod<[{
        Returns whether this instance of the type is a buffer type for
        bufferization purposes. A type overrides this when only some of its
        instances are, for example when that depends on its parameters.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isBufferLike",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return true;"
    >
  ];

  let extraClassOf = [{
    return $_type.isBufferLike();
  }];
}

#endif // BUFFERIZATION_TYPE_INTERFACES
