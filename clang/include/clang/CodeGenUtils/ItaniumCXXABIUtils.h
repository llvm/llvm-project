//===--- ItaniumCXXABIUtils.h - Shared Itanium C++ ABI queries --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file holds the Itanium C++ ABI type_info flag values, together with
// the queries that both classic CodeGen and CIR CodeGen need while lowering
// ABI constructs whose encoding the ABI specifies in terms of the AST.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_CODEGENUTILS_ITANIUMCXXABIUTILS_H
#define LLVM_CLANG_CODEGENUTILS_ITANIUMCXXABIUTILS_H

#include "clang/AST/ASTContext.h"
#include "clang/Basic/CodeGenOptions.h"
#include "clang/Basic/Sanitizers.h"
#include "llvm/TargetParser/Triple.h"

namespace clang::CodeGenUtils {

/// Flags for abi::__pbase_type_info.
enum PointerTypeInfoFlags {
  /// PTI_Const - Type has const qualifier.
  PTI_Const = 0x1,

  /// PTI_Volatile - Type has volatile qualifier.
  PTI_Volatile = 0x2,

  /// PTI_Restrict - Type has restrict qualifier.
  PTI_Restrict = 0x4,

  /// PTI_Incomplete - Type is incomplete.
  PTI_Incomplete = 0x8,

  /// PTI_ContainingClassIncomplete - Containing class is incomplete.
  /// (in pointer to member).
  PTI_ContainingClassIncomplete = 0x10,

  /// PTI_TransactionSafe - Pointee is transaction_safe function (C++ TM TS).
  // PTI_TransactionSafe = 0x20,

  /// PTI_Noexcept - Pointee is noexcept function (C++1z).
  PTI_Noexcept = 0x40,
};

/// Flags for abi::__vmi_class_type_info.
enum VMIClassTypeInfoFlags {
  /// VMI_NonDiamondRepeat - Class has non-diamond repeated inheritance.
  VMI_NonDiamondRepeat = 0x1,

  /// VMI_DiamondShaped - Class is diamond shaped.
  VMI_DiamondShaped = 0x2
};

/// Flags for abi::__base_class_type_info.
enum BaseClassTypeInfoFlags {
  /// BCTI_Virtual - Base class is virtual.
  BCTI_Virtual = 0x1,

  /// BCTI_Public - Base class is public.
  BCTI_Public = 0x2
};

/// Return whether the given record decl has a "single, public, non-virtual
/// base at offset zero (i.e. the derived class is dynamic iff the base is)",
/// according to Itanium C++ ABI, 2.95p6b.
bool canUseSingleInheritance(const CXXRecordDecl *RD);

/// Compute the src2dst_offset hint as described in the Itanium C++ ABI [2.9.7].
CharUnits computeOffsetHint(ASTContext &Ctx, const CXXRecordDecl *Src,
                            const CXXRecordDecl *Dst);

/// Compute the value of the flags member in abi::__vmi_class_type_info.
unsigned computeVMIClassTypeInfoFlags(const CXXRecordDecl *RD);

/// Returns whether the given type contains an incomplete class type.  This is
/// true if
///
///   * The given type is an incomplete class type.
///   * The given type is a pointer type whose pointee type contains an
///     incomplete class type.
///   * The given type is a member pointer type whose class is an incomplete
///     class type.
///   * The given type is a member pointer type whose pointee type contains an
///     incomplete class type.
bool containsIncompleteClassType(QualType Ty);

/// Compute the flags for a __pbase_type_info, and remove the corresponding
/// pieces from \p Type.
unsigned extractPBaseFlags(const ASTContext &Ctx, QualType &Type);

/// Returns whether the type information for the given type exists in the
/// standard library.
bool isStandardLibraryRTTIDescriptor(QualType Ty);

/// Returns the class whose type id the type test of the virtual call \p CE to
/// \p MD uses: the most derived class of the object that shares the vptr of
/// the class declaring \p MD.
const CXXRecordDecl *
getVCallTypeTestClass(const ASTContext &Ctx, const CXXMethodDecl *MD,
                      const CallExpr *CE, const SanitizerSet &SanOpts,
                      const CodeGenOptions &CGOpts, const llvm::Triple &Triple);

} // namespace clang::CodeGenUtils

#endif // LLVM_CLANG_CODEGENUTILS_ITANIUMCXXABIUTILS_H
