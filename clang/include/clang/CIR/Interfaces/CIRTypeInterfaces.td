//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines cir type interfaces.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_INTERFACES_CIRTYPEINTERFACES_TD
#define CLANG_CIR_INTERFACES_CIRTYPEINTERFACES_TD

include "mlir/IR/OpBase.td"

def CIR_IntTypeInterface : TypeInterface<"IntTypeInterface"> {
  let description = [{
    Contains helper functions to query properties about an integer type.
  }];
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<[{
        Returns true if this is a signed integer type.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isSigned",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return $_type.isSigned();
      }]
    >,
    InterfaceMethod<[{
        Returns true if this is an unsigned integer type.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isUnsigned",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return $_type.isUnsigned();
      }]
    >,
    InterfaceMethod<[{
        Returns the bit width of this integer type.
      }],
      /*retTy=*/"unsigned",
      /*methodName=*/"getWidth",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return $_type.getWidth();
      }]
    >
  ];
}

def CIR_FPTypeInterface : TypeInterface<"FPTypeInterface"> {
  let description = [{
    Contains helper functions to query properties about a floating-point type.
  }];
  let cppNamespace = "::cir";

  let methods = [
    InterfaceMethod<[{
        Returns the bit width of this floating-point type.
      }],
      /*retTy=*/"unsigned",
      /*methodName=*/"getWidth",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
          return llvm::APFloat::semanticsSizeInBits($_type.getFloatSemantics());
        }]
    >,
    InterfaceMethod<[{
        Return the mantissa width.
      }],
      /*retTy=*/"unsigned",
      /*methodName=*/"getFPMantissaWidth",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
          return llvm::APFloat::semanticsPrecision($_type.getFloatSemantics());
        }]
    >,
    InterfaceMethod<[{
        Return the float semantics of this floating-point type.
      }],
      /*retTy=*/"const llvm::fltSemantics &",
      /*methodName=*/"getFloatSemantics"
    >,
  ];
}

def CIR_SizedTypeInterface : TypeInterface<"SizedTypeInterface"> {
  let description = [{
    Annotates types that have known size. Types that don't have a size are
    abstract types and void.
  }];
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<[{
        Returns true if this is a sized type. This mirrors sizedness from the
        clang AST, where a type is sized if it has a known size.
        By default type defining this interface returns true,
        but this can be overridden if sizedness depends on properties of the type.
        For example, whether a struct is not sized if it is incomplete.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isSized",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return true;
      }]
    >,
  ];
}

def CIR_RecordTypeInterface : TypeInterface<"RecordType"> {
  let description = [{
    Implemented by both record kinds, !cir.struct and !cir.union, for code
    that handles either. Methods only one kind has, such as getPadding or
    getUnionStorageType, stay on the concrete type.
  }];
  let cppNamespace = "::cir";
  let methods = [
    InterfaceMethod<"", "llvm::ArrayRef<mlir::Type>", "getMembers">,
    InterfaceMethod<"", "mlir::StringAttr", "getName">,
    InterfaceMethod<"", "bool", "isIncomplete">,
    InterfaceMethod<"", "bool", "getPacked">,
    InterfaceMethod<"", "bool", "getPadded">,
    InterfaceMethod<"", "llvm::ArrayRef<cir::RecordMemberKind>",
                    "getMemberKinds">,
    InterfaceMethod<"", "std::string", "getKindAsStr">,
    InterfaceMethod<"", "uint64_t", "getElementOffset",
                    (ins "const mlir::DataLayout &":$dataLayout,
                         "unsigned":$idx)>,
    InterfaceMethod<"", "bool", "isABIConvertedRecord">,
    InterfaceMethod<"", "mlir::StringAttr", "getABIConvertedName">,
    InterfaceMethod<"", "void", "removeABIConversionNamePrefix">,
  ];

  let extraClassDeclaration = [{
    bool isComplete() const { return !isIncomplete(); }
    size_t getNumElements() const { return getMembers().size(); }
    mlir::Type getElementType(size_t idx) const { return getMembers()[idx]; }
    std::string getPrefixedName() const {
      return getKindAsStr() + "." + getName().getValue().str();
    }

    bool isClass() const;
    bool isStruct() const;
    bool isUnion() const;

    /// Whether no member holds data.  Vacuously true for a complete record
    /// with no members, and false for an incomplete one, whose members are not
    /// known yet.  A union's tail-padding slot is not a member and does not
    /// count.
    bool isEmptyForABI() const;

    /// One `Data` kind per member.  Takes the member list rather than a count
    /// so the length cannot drift from the record it describes.
    static llvm::SmallVector<cir::RecordMemberKind>
    getAllDataKinds(llvm::ArrayRef<mlir::Type> members);

    /// \p padding is union-only.  A struct carries its padding as a member
    /// marked pad.
    void complete(llvm::ArrayRef<mlir::Type> members, bool packed,
                  mlir::Type padding,
                  llvm::ArrayRef<cir::RecordMemberKind> memberKinds);
    bool isLayoutIdentical(const RecordType &other);
  }];
}

#endif // CLANG_CIR_INTERFACES_CIRTYPEINTERFACES_TD
