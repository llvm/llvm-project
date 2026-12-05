//===- FortranVariableInterface.td -------------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines an interface for operations defining Fortran variables.
//
//===----------------------------------------------------------------------===//

#ifndef FORTRANVARIABLEINTERFACE
#define FORTRANVARIABLEINTERFACE

include "mlir/IR/OpBase.td"


def fir_FortranVariableOpInterface : OpInterface<"FortranVariableOpInterface"> {
  let description = [{
    Interface for operations that create Fortran like variables in order to
    query about all their Fortran properties.
  }];

  let methods =
      [InterfaceMethod<
           /*desc=*/"Get the address produced by the definition",
           /*retTy=*/"mlir::Value",
           /*methodName=*/"getBase",
           /*args=*/(ins),
           /*methodBody=*/[{}],
           /*defaultImplementation=*/[{
        ConcreteOp op = mlir::cast<ConcreteOp>(this->getOperation());
        return op.getResult();
      }]>,
       InterfaceMethod<
           /*desc=*/"Get Fortran attributes",
           /*retTy=*/"std::optional<fir::FortranVariableFlagsEnum>",
           /*methodName=*/"getFortranAttrs",
           /*args=*/(ins),
           /*methodBody=*/[{}],
           /*defaultImplementation=*/[{
        ConcreteOp op = mlir::cast<ConcreteOp>(this->getOperation());
        return op.getFortran_attrs();
      }]>,
       InterfaceMethod<
           /*desc=*/"Get the shape of the variable. May be a null value.",
           /*retTy=*/"mlir::Value",
           /*methodName=*/"getShape",
           /*args=*/(ins),
           /*methodBody=*/[{}],
           /*defaultImplementation=*/[{
        ConcreteOp op = mlir::cast<ConcreteOp>(this->getOperation());
        return op.getShape();
      }]>,
       InterfaceMethod<
           /*desc=*/"Get explicit type parameters of the variable",
           /*retTy=*/"mlir::OperandRange",
           /*methodName=*/"getExplicitTypeParams",
           /*args=*/(ins),
           /*methodBody=*/[{}],
           /*defaultImplementation=*/[{
        ConcreteOp op = mlir::cast<ConcreteOp>(this->getOperation());
        return op.getTypeparams();
      }]>,
       InterfaceMethod<
           /*desc=*/"Set Fortran attributes",
           /*retTy=*/"void",
           /*methodName=*/"setFortranAttrs",
           /*args=*/(ins "fir::FortranVariableFlagsEnum":$flags),
           /*methodBody=*/[{}],
           /*defaultImplementation=*/[{
        ConcreteOp op = mlir::cast<ConcreteOp>(this->getOperation());
        op.setFortran_attrs(fir::FortranVariableFlagsAttr::get(op->getContext(), flags));
      }]>,
  ];

  let extraClassDeclaration = [{

    /// Get the sequence type or scalar value type corresponding to this
    /// variable.
    mlir::Type getElementOrSequenceType() {
      mlir::Type type = fir::unwrapPassByRefType(fir::unwrapRefType(getBase().getType()));
      if (auto boxCharType = mlir::dyn_cast<fir::BoxCharType>(type))
        return boxCharType.getEleTy();
      return type;
    }

    /// Get the scalar value type corresponding to this variable.
    mlir::Type getElementType() {
      return fir::unwrapSequenceType(getElementOrSequenceType());
    }

    /// Is the variable an array?
    bool isArray() {
      return mlir::isa<fir::SequenceType>(getElementOrSequenceType());
    }

    /// Return the rank of the entity if it is known at compile time.
    std::optional<unsigned> getRank() {
      if (auto sequenceType =
            mlir::dyn_cast<fir::SequenceType>(getElementOrSequenceType())) {
        if (sequenceType.hasUnknownShape())
          return {};
        return sequenceType.getDimension();
      }
      return 0;
    }

    /// Is this variable a Fortran pointer?
    bool isPointer() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::pointer);
    }

    /// Is this variable a Cray pointer?
    bool isCrayPointer() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::cray_pointer);
    }

    /// Is this variable a Cray pointee?
    bool isCrayPointee() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::cray_pointee);
    }

    /// Is this variable a Fortran allocatable?
    bool isAllocatable() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::allocatable);
    }

    /// Is this variable a Fortran optional?
    bool isOptional() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::optional);
    }

    /// Does this variable have the Fortran CONTIGUOUS attribute?
    /// Note that not having this attribute does not imply the
    /// variable is not contiguous.
    bool hasContiguousAttr() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::contiguous);
    }

    /// Is this a Fortran character variable?
    bool isCharacter() {
      return mlir::isa<fir::CharacterType>(getElementType());
    }

    /// Is this a Fortran character variable with an explicit length?
    bool hasExplicitCharLen() {
      return isCharacter() && !getExplicitTypeParams().empty();
    }

    /// Return the length of explicit length character variable.
    mlir::Value getExplicitCharLen() {
      assert(hasExplicitCharLen() && "must be an explicit length character");
      return getExplicitTypeParams()[0];
    }

    /// Is this variable represented as a fir.box or fir.class value?
    bool isBoxValue() {
      return mlir::isa<fir::BaseBoxType>(getBase().getType());
    }

    /// Is this variable represented as a fir.box or fir.class address?
    bool isBoxAddress() {
      return fir::isBoxAddress(getBase().getType());
    }

    /// Is this variable represented as the value or address of a fir.box or
    /// fir.class?
    bool isBox() {
      return fir::isBoxAddressOrValue(getBase().getType());
    }

    /// Is this variable a Fortran parameter?
    bool isParameter() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::parameter);
    }

    /// Is this a host associated variable?
    bool isHostAssoc() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::host_assoc);
    }

    /// Is this variable a Fortran target?
    bool isTarget() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::target);
    }

    /// Is this variable captured in an internal procedure via Fortran host association?
    bool isCapturedInInternalProcedure() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::internal_assoc);
    }

    /// Is this variable a Fortran intent(in)?
    bool isIntentIn() {
      auto attrs = getFortranAttrs();
      return attrs && bitEnumContainsAny(*attrs,
                        fir::FortranVariableFlagsEnum::intent_in);
    }

    /// Interface verifier imlementation for declare operations.
    llvm::LogicalResult verifyDeclareLikeOpImpl(mlir::Value memRef);

  }];

  let cppNamespace = "fir";

}

def fir_FortranVariableStorageOpInterface
    : OpInterface<"FortranVariableStorageOpInterface",
                  [fir_FortranVariableOpInterface]> {
  let description = [{
    An extension of FortranVariableOpInterface for operations that provide
    information about the physical storage layout of the variable.
    The operations provide the raw address of the physical storage
    and the byte offset where the variable begins within the physical
    storage.
    The storage is a reference to an array of known size consisting
    of i8 elements. This is how Flang represents COMMON and EQUIVALENCE
    storage blocks with the member variables located within the storage
    at different offsets. The storage offset for a variable must not
    exceed the storage size. Note that the zero-sized variables
    may start at the offset that is after the final byte of the storage.
    When getStorage() returns nullptr, getStorageOffset() must return 0.
    This means that nothing is known about the physical storage
    of the variable (beyond the information maybe provided
    by the concrete operation itself, e.g. fir.declare defines
    the physical storage of a variable via memref operand,
    where the variable starts).
  }];

  let methods =
      [InterfaceMethod<
           /*desc=*/"Returns the raw address of the physical storage",
           /*retTy=*/"mlir::Value",
           /*methodName=*/"getStorage",
           /*args=*/(ins),
           /*methodBody=*/[{}],
           /*defaultImplementation=*/[{
        ConcreteOp op = mlir::cast<ConcreteOp>(this->getOperation());
        return op.getStorage();
      }]>,
       InterfaceMethod<
           /*desc=*/"Returns the byte offset where the variable begins "
                    "within the physical storage",
           /*retTy=*/"std::uint64_t",
           /*methodName=*/"getStorageOffset",
           /*args=*/(ins),
           /*methodBody=*/[{}],
           /*defaultImplementation=*/[{
        ConcreteOp op = mlir::cast<ConcreteOp>(this->getOperation());
        return op.getStorageOffset();
      }]>,
  ];

  let cppNamespace = "fir";
  let verify =
      [{ return detail::verifyFortranVariableStorageOpInterface($_op); }];
}

def fir_FortranObjectViewOpInterface
    : OpInterface<"FortranObjectViewOpInterface"> {
  let description = [{
    Interface for operations that may produce results that allow accessing
    objects in memory based on the operands of these operations.
    For example:
    ```
    %0 = fir.convert %x : (!llvm.ptr) -> !fir.llvm_ptr<i32>
    ```
    When the result of `fir.convert` is used to access an object in memory,
    FIR alias analysis may want to pass through `fir.convert` to be able
    to find the original Fortran object that is being accessed.
    This interface provides methods that allow discovering information
    about the accessed object and the characteristics of the resulting
    "view" of the object, e.g. whether the result and the input
    access the object from the same location within the object or
    whether they are offsetted (which may happen, for example, in case of
    `fir.array_coor` operation).
  }];
  let cppNamespace = "::fir";

  let methods =
      [InterfaceMethod<
           /*desc=*/
           [{ Returns the operand which the given OpResult is based on,
              or a null Value if that result has no view source. }],
           /*retTy=*/"::mlir::Value",
           /*methodName=*/"getViewSource",
           /*args=*/(ins "::mlir::OpResult":$resultView),
           /*methodBody=*/"",
           /*defaultImplementation=*/[{
        assert($_op.getOperation() == resultView.getOwner() &&
               "resultView must be a result of this operation");
        return $_op.getViewSource(resultView);
      }]>,
       InterfaceMethod<
           /*desc=*/[{
        Returns the constant offset (in bytes) applied to the corresponding
        operand to produce the resulting view.
        If it is not possible to identify the constant offset,
        the result is nullopt.
        Note that the offset may be negative, e.g. when addressing
        an array section with a negative stride.
      }],
           /*retTy=*/"std::optional<std::int64_t>",
           /*methodName=*/"getViewOffset",
           /*args=*/(ins "::mlir::OpResult":$resultView),
           /*methodBody=*/"",
           /*defaultImplementation=*/[{
        assert($_op.getOperation() == resultView.getOwner() &&
               "resultView must be a result of this operation");
        return $_op.getViewOffset(resultView);
      }]>,
  ];
}

def fir_FortranObjectLoadOpInterface
    : OpInterface<"FortranObjectLoadOpInterface"> {
  let description = [{
    Interface for operations that produce a result by reading the contents
    of a memory reference passed as one of their operands.
    For example:
    ```
    %0 = fir.load %x : !fir.ref<!fir.box<!fir.heap<f32>>>
    ```
    This is the value-producing counterpart of
    `FortranObjectViewOpInterface`: a view op forwards an *address*, while
    an op implementing this interface yields the *value* that was read from
    an address. FIR alias analysis uses it to continue the walk from a
    loaded descriptor to the memory it was read from, so that it can find
    the original Fortran object that the descriptor refers to.

    The interface describes provenance only. It states where the result was
    read from; it does not state that the operation is a pure load. An
    implementation may produce a result that depends on more than the
    contents of the memory reference, in which case it must model those
    extra dependences through its memory effects. Consumers must therefore
    not use this interface to justify value-based transformations such as
    CSE or load forwarding.
  }];
  let cppNamespace = "::fir";

  let methods =
      [InterfaceMethod<
           /*desc=*/
           [{ Returns the memory reference operand that the given OpResult
              was read from. }],
           /*retTy=*/"::mlir::Value",
           /*methodName=*/"getLoadSource",
           /*args=*/(ins "::mlir::OpResult":$resultValue),
           /*methodBody=*/"",
           /*defaultImplementation=*/[{
        assert($_op.getOperation() == resultValue.getOwner() &&
               "resultValue must be a result of this operation");
        return $_op.getLoadSource(resultValue);
      }]>,
  ];
}

def fir_FortranObjectStoreOpInterface
    : OpInterface<"FortranObjectStoreOpInterface"> {
  let description = [{
    Interface for operations that store values into memory. It names the
    bits an operation stores and the operands that receive them. The source
    is an SSA operand, one dereference of an operand or symbol, a symbol's
    address, or a source the operation cannot name. For example:
    ```
    // {Operand, %v} -> {%p}
    fir.store %v to %p : !fir.ref<i32>
    // {Operand | Contents, %x} -> {%y}
    fir.copy %x to %y : !fir.ref<!t>, !fir.ref<!t>
    ```
    This is the storing counterpart of `FortranObjectLoadOpInterface`. It
    lets an analysis tell an operand whose value may reach memory, e.g. an
    address that escapes, from an operand that is only used to access
    memory.

    An operation reports every value that it stores, including the values
    that a procedure it calls may store, e.g. a final subroutine that an
    assignment calls. Bits computed from the value of an operand, e.g. an
    address at an offset from it, have that operand as their source.
    One dereference of a descriptor is the data that it describes.
    Other bits have an unknown source, e.g. the data of a descriptor in memory,
    which is two dereferences of its address, or a descriptor
    that the operation builds for memory that it allocates, even
    if its bounds come from an operand. `fir::getDataSource` gives the source
    of the data     of a Fortran entity. A location names the operand that
    identifies the memory receiving the bits, e.g. the address of
    `fir.store` or the variable on the left-hand side of `hlfir.assign`.
    A value that the operation keeps in a resource that no pointer can
    address, e.g. the state of a runtime, goes to a location that names no
    operand.
  }];
  let cppNamespace = "::fir";

  let methods = [
    InterfaceMethod<"Appends each value stored by this operation.",
      "void", "getStoredValues",
      (ins "::llvm::SmallVectorImpl<::fir::StoredValue> &":$stored)>,
  ];
}

#endif  // FORTRANVARIABLEINTERFACE
