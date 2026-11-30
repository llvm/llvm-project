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
  }];

  let methods = [
    InterfaceMethod<[{
        Builds the operations that deallocate `buffer`, a value of this type.
        An implementation may require that `buffer` is the originally
        allocated value. Returns failure if this type does not support
        deallocation, which is the default.
      }],
      /*retTy=*/"::mlir::LogicalResult",
      /*methodName=*/"genFree",
      /*args=*/(ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
                    "::mlir::Value":$buffer),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return ::mlir::failure();"
    >,
    InterfaceMethod<[{
        Builds an `index` value that identifies the allocation that `buffer`,
        a value of this type, belongs to. The values built for two buffers,
        possibly of different buffer-like types, are equal if and only if the
        buffers belong to the same allocation. Returns failure if this type
        does not support identifying allocations, which is the default.
      }],
      /*retTy=*/"::mlir::FailureOr<::mlir::Value>",
      /*methodName=*/"genIdentity",
      /*args=*/(ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
                    "::mlir::Value":$buffer),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return ::mlir::failure();"
    >
  ];
}

#endif // BUFFERIZATION_TYPE_INTERFACES
