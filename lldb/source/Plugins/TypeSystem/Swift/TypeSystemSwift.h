//===-- TypeSystemSwift.h -------------------------------------------------===//
//
// This source file is part of the Swift.org open source project
//
// Copyright (c) 2014 - 2020 Apple Inc. and the Swift project authors
// Licensed under Apache License v2.0 with Runtime Library Exception
//
// See https://swift.org/LICENSE.txt for license information
// See https://swift.org/CONTRIBUTORS.txt for the list of Swift project authors
//
//===----------------------------------------------------------------------===//

#ifndef liblldb_TypeSystemSwift_h_
#define liblldb_TypeSystemSwift_h_

#include "lldb/Symbol/CompilerType.h"
#include "lldb/Symbol/SymbolFile.h"
#include "lldb/Symbol/Type.h"
#include "lldb/Symbol/TypeSystem.h"
#include "lldb/Utility/ConstString.h"
#include "lldb/Utility/Flags.h"
#include "lldb/lldb-enumerations.h"
#include "lldb/lldb-private.h"
#include "swift/Demangling/ManglingFlavor.h"

namespace clang {
class Decl;
}

namespace lldb_private {
class TypeSystemClang;
class SwiftASTContext;
class SwiftASTContextForExpressions;
class TypeSystemSwift;
class TypeSystemSwiftTypeRef;
class TypeSystemSwiftTypeRefForExpressions;
typedef std::shared_ptr<TypeSystemSwift> TypeSystemSwiftSP;
typedef std::shared_ptr<TypeSystemSwiftTypeRef> TypeSystemSwiftTypeRefSP;
typedef std::shared_ptr<TypeSystemSwiftTypeRefForExpressions>
    TypeSystemSwiftTypeRefForExpressionsSP;
typedef std::shared_ptr<SwiftASTContext> SwiftASTContextSP;
typedef std::shared_ptr<SwiftASTContextForExpressions>
    SwiftASTContextForExpressionsSP;

/// The implementation of lldb::Type's m_payload field for TypeSystemSwift.
class TypePayloadSwift {
public:
  enum class Options : uint32_t {
    FixedValueBuffer = 1,
    IsMarkerProtocol = 1 << 1,
    IsForeignReferenceType = 1 << 2,
    IsClassConstrainedProtocol = 1 << 3,
    IsCFType = 1 << 4
  };
  TypePayloadSwift() = default;

  explicit TypePayloadSwift(Options option) {
    m_flags.Set(llvm::to_underlying(option));
  }

  explicit TypePayloadSwift(Type::Payload opaque_payload) {
    m_flags.Reset(opaque_payload);
  }

  operator Type::Payload() { return m_flags.Get(); }

  void SetOption(Options option) { m_flags.Set(llvm::to_underlying(option)); }

  /// \return whether this is a Swift fixed-size buffer. Resilient variables in
  /// fixed-size buffers may be indirect depending on the runtime size of the
  /// type. This is more a property of the value than of its type.
  bool IsFixedValueBuffer() {
    return m_flags.Test(llvm::to_underlying(Options::FixedValueBuffer));
  }
  bool IsMarkerProtocol() {
    return m_flags.Test(llvm::to_underlying(Options::IsMarkerProtocol));
  }
  /// \return whether this is a Clang-imported type with reference semantics.
  bool IsForeignReferenceType() {
    return m_flags.Test(llvm::to_underlying(Options::IsForeignReferenceType));
  }
  /// \return whether this is a protocol that only classes can conform to.
  bool IsClassConstrainedProtocol() {
    return m_flags.Test(
        llvm::to_underlying(Options::IsClassConstrainedProtocol));
  }
  /// \return whether this is an imported Core Foundation type, which is a
  /// class in Swift but a pointer to a struct in the Clang debug info.
  bool IsCFType() {
    return m_flags.Test(llvm::to_underlying(Options::IsCFType));
  }

private:
  Flags m_flags;
};

/// Abstract base class for all Swift TypeSystems.
///
/// Swift CompilerTypes are either a mangled name or a Swift AST
/// type. If the typesystem is a TypeSystemSwiftTypeRef, they are
/// mangled names.
///
/// \verbatim
///                      TypeSystem (abstract)
///                            │
///                            ↓
///                      TypeSystemSwift (abstract)
///                        │         │
///                        ↓         ↓
///    TypeSystemSwiftTypeRef ⟷ SwiftASTContextForModules (deprecated)
///               │                                  │
///               ↓                                  ↓
///  TypeSystemSwiftTypeRefForExpressions ⟷ SwiftASTContextForExpressions
///
///
/// Memory management:
///
/// A per-module TypeSystemSwiftTypeRef owns a lazily initialized
/// SwiftASTContext. A SwiftASTContextForExpressions owns a
/// TypeSystemSwiftTypeRef.
///
/// \endverbatim
///
/// Static vs. runtime types:
///
/// Static Swift types generally don't know their own size or memory
/// layout, because the layout can depend on runtime information
/// (e.g., resilient library types, generics, ...)  Similar to the
/// Objective-C runtime, SwiftLanguageRuntime can return the *runtime
/// type* of a static type.  Because runtime types are bound to a
/// process, they can use the SwiftLanguageRuntime to answer size and
/// layout queries. Runtime types are created in a target's scratch
/// typesystem, never in a per-module typesystem.
///
/// \verbatim
///   static type            (per-module TypeSystemSwiftTypeRef)
///     - mangled name
///     - no size or layout information
///                  │
///                  │   SwiftLanguageRuntime::GetRuntimeType()
///                  │
///                  ↓
///   runtime type           (scratch TypeSystemSwiftTypeRefForExpressions)
///     - bound to a process / runtime
///     - answers size and layout queries via process' SwiftLanguageRuntime
/// \endverbatim
class TypeSystemSwift : public TypeSystem {
  /// LLVM RTTI support.
  static char ID;

public:
  /// LLVM RTTI support.
  /// \{
  bool isA(const void *ClassID) const override { return ClassID == &ID; }
  static bool classof(const TypeSystem *ts) { return ts->isA(&ID); }
  /// \}

  TypeSystemSwift();

  /// PluginInterface functions.
  /// \{
  static void Initialize();
  static void Terminate();
  llvm::StringRef GetPluginName() override { return GetPluginNameStatic(); }
  static llvm::StringRef GetPluginNameStatic() { return "swift"; }
  /// \}

  class LanguageFlags {
  public:
    enum : uint64_t {
      eIsIndirectEnumCase = 0x1ULL
    };

  private:
    LanguageFlags() = delete;
  };

  const std::string &GetDescription() const { return m_description; }
  static LanguageSet GetSupportedLanguagesForTypes();
  /// Returns true if the given flag is present in the given compile unit.
  static bool CheckFlagInCU(CompileUnit *cu, const char *flag);
  static bool ShouldEnableCXXInterop(CompileUnit *cu);
  static bool ShouldEnableEmbeddedSwift(CompileUnit *cu);

  virtual SwiftASTContextSP
  GetSwiftASTContext(const SymbolContext &sc) const = 0;
  virtual TypeSystemSwiftTypeRefSP GetTypeSystemSwiftTypeRef() = 0;
  virtual std::shared_ptr<const TypeSystemSwiftTypeRef>
  GetTypeSystemSwiftTypeRef() const = 0;

  virtual lldb::TargetWP GetTargetWP() const = 0;

  virtual bool IsImportedType(lldb::opaque_compiler_type_t type,
                              CompilerType *original_type) = 0;
  /// \return whether \p type is a Clang-imported type with reference
  /// semantics. Such a type is mangled like a C struct.
  static bool IsForeignReferenceType(CompilerType type);
  virtual bool IsForeignReferenceType(lldb::opaque_compiler_type_t type) = 0;
  /// \return whether \p type is an imported Core Foundation type. Swift
  /// imports these as classes, but LLDB presents values of them like the
  /// pointers their Clang types are.
  static bool IsCFType(CompilerType type);
  virtual bool IsCFType(lldb::opaque_compiler_type_t type) = 0;
  virtual bool IsErrorType(lldb::opaque_compiler_type_t type,
                           const ExecutionContext *exe_ctx) = 0;
  virtual CompilerType GetErrorType(swift::Mangle::ManglingFlavor flavor) = 0;
  virtual CompilerType GetWeakReferent(lldb::opaque_compiler_type_t type) {
    return {};
  }
  virtual CompilerType GetReferentType(lldb::opaque_compiler_type_t type) = 0;
  static CompilerType GetInstanceType(CompilerType ct,
                                      ExecutionContextScope *exe_scope);
  virtual CompilerType GetInstanceType(lldb::opaque_compiler_type_t type,
                                       ExecutionContextScope *exe_scope) = 0;
  /// Return the static type if this is a DynamicSelf type else the input type.
  virtual CompilerType GetStaticSelfType(lldb::opaque_compiler_type_t type) = 0;
  enum class TypeAllocationStrategy { eInline, ePointer, eDynamic, eUnknown };
  struct TupleElement {
    ConstString element_name;
    CompilerType element_type;
    
    TupleElement() = default;
    TupleElement(ConstString name, CompilerType type)
        : element_name(name), element_type(type) {}
  };
  virtual CompilerType
  CreateTupleType(const std::vector<TupleElement> &elements,
                  swift::Mangle::ManglingFlavor flavor) = 0;
  virtual bool IsTupleType(lldb::opaque_compiler_type_t type) = 0;

  enum class NonTriviallyManagedReferenceKind : uint8_t {
    eWeak,
    eUnowned,
    eUnmanaged
  };
  virtual std::optional<NonTriviallyManagedReferenceKind>
  GetNonTriviallyManagedReferenceKind(lldb::opaque_compiler_type_t type) = 0;

  /// Creates a GenericTypeParamType with the desired depth and index.
  virtual CompilerType
  CreateGenericTypeParamType(unsigned int depth, unsigned int index,
                             swift::Mangle::ManglingFlavor flavor) = 0;

  using TypeSystem::DumpTypeDescription;
  virtual void DumpTypeDescription(
      lldb::opaque_compiler_type_t type, bool print_help_if_available,
      bool print_extensions_if_available,
      lldb::DescriptionLevel level = lldb::eDescriptionLevelFull,
      ExecutionContextScope *exe_scope = nullptr) = 0;
  virtual void DumpTypeDescription(
      lldb::opaque_compiler_type_t type, Stream *s,
      bool print_help_if_available, bool print_extensions_if_available,
      lldb::DescriptionLevel level = lldb::eDescriptionLevelFull,
      ExecutionContextScope *exe_scope = nullptr) = 0;

  /// Create a CompilerType from a mangled Swift type name.
  virtual CompilerType
  GetTypeFromMangledTypename(ConstString mangled_typename) = 0;
  virtual CompilerType GetGenericArgumentType(lldb::opaque_compiler_type_t type,
                                              size_t idx) = 0;

  /// Use API notes or ClangImporter to determine the swiftified name
  /// of \p clang_decl.
  virtual std::string GetSwiftName(const clang::Decl *clang_decl,
                                   TypeSystemClang &clang_typesystem) = 0;

  CompilerType GetBuiltinRawPointerType(swift::Mangle::ManglingFlavor flavor);
  CompilerType
  GetBuiltinUnknownObjectType(swift::Mangle::ManglingFlavor flavor);
  CompilerType GetBoolType(swift::Mangle::ManglingFlavor flavor);
  CompilerType GetUnsafeRawPointerType(swift::Mangle::ManglingFlavor flavor);
  /// The unsubstituted FixedArray<A, B> type.
  CompilerType
  GetUnsubstitutedFixedArrayType(swift::Mangle::ManglingFlavor flavor);
  CompilerType Get(swift::Mangle::ManglingFlavor flavor);
  CompilerType GetUInt64Type(swift::Mangle::ManglingFlavor flavor);
  CompilerType GetTaskPriorityType(swift::Mangle::ManglingFlavor flavor);
  CompilerType
  GetOptionalUnsafeRawPointerType(swift::Mangle::ManglingFlavor flavor);
  CompilerType GetUnsafeCurrentTaskType(swift::Mangle::ManglingFlavor flavor);
  CompilerType GetUInt8Type(swift::Mangle::ManglingFlavor flavor);
  CompilerType GetAnyType(swift::Mangle::ManglingFlavor flavor);

  /// Attempts to convert a Clang type into a Swift type.
  /// For example, int is converted to Int32.
  virtual CompilerType
  ConvertClangTypeToSwiftType(CompilerType clang_type,
                              swift::Mangle::ManglingFlavor flavor) = 0;

  /// \see lldb_private::TypeSystem::Dump
  void Dump(llvm::raw_ostream &output, llvm::StringRef filter,
            bool show_color) override;

  lldb::Format GetFormat(lldb::opaque_compiler_type_t type) override;

  /// Unavailable hardcoded functions that don't make sense for Swift.
  /// \{
  ConstString DeclContextGetName(void *opaque_decl_ctx) override { return {}; }
  ConstString DeclContextGetScopeQualifiedName(void *opaque_decl_ctx) override {
    return {};
  }
  bool DeclContextIsClassMethod(void *opaque_decl_ctx) override {
    return false;
  }
  lldb::LanguageType DeclContextGetLanguage(void *) override {
    return lldb::eLanguageTypeSwift;
  }
  bool IsRuntimeGeneratedType(lldb::opaque_compiler_type_t type) override {
    return false;
  }
  bool IsCharType(lldb::opaque_compiler_type_t type) override { return false; }
  bool IsCompleteType(lldb::opaque_compiler_type_t type) override {
    return true;
  }
  bool IsConst(lldb::opaque_compiler_type_t type) override { return false; }
  bool IsFloatingPointType(lldb::opaque_compiler_type_t type) override;
  bool IsIntegerType(lldb::opaque_compiler_type_t type,
                     bool &is_signed) override;
  bool IsScopedEnumerationType(lldb::opaque_compiler_type_t type) override {
    return false;
  }
  CompilerType
  GetEnumerationIntegerType(lldb::opaque_compiler_type_t type) override {
    return {};
  }
  bool IsScalarType(lldb::opaque_compiler_type_t type) override;
  bool IsVectorType(lldb::opaque_compiler_type_t type,
                    CompilerType *element_type, uint64_t *size) override {
    return false;
  }
  uint32_t IsHomogeneousAggregate(lldb::opaque_compiler_type_t type,
                                  CompilerType *base_type_ptr) override {
    return 0;
  }
  bool IsBlockPointerType(lldb::opaque_compiler_type_t type,
                          CompilerType *function_pointer_type_ptr) override {
    return false;
  }
  /* TO_UPSTREAM(BoundsSafety) ON */
  bool IsBoundsSafetyIndexable(lldb::opaque_compiler_type_t type) override {
    return false;
  }
  bool IsBoundsSafetyBidiIndexable(lldb::opaque_compiler_type_t type) override {
    return false;
  }
  /* TO_UPSTREAM(BoundsSafety) OFF */
  bool IsMemberFunctionPointerType(
          lldb::opaque_compiler_type_t type) override {
    return false;
  }
  bool IsMemberDataPointerType(lldb::opaque_compiler_type_t type) override {
    return false;
  }
  bool IsPolymorphicClass(lldb::opaque_compiler_type_t type) override {
    return false;
  }
  bool IsBeingDefined(lldb::opaque_compiler_type_t type) override {
    return false;
  }
  bool GetCompleteType(lldb::opaque_compiler_type_t type) override {
    return true;
  }
  bool CanPassInRegisters(const CompilerType &type) override {
    // FIXME: Implement this. There was an abort() here to figure out which
    // tests where hitting this code. At least TestSwiftReturns and
    // TestSwiftStepping were failing because of this Darwin.
    return false;
  }
  lldb::LanguageType
  GetMinimumLanguage(lldb::opaque_compiler_type_t type) override {
    assert(type && "CompilerType::GetMinimumLanguage() is not supposed to "
                   "forward calls with NULL types ");
    return lldb::eLanguageTypeSwift;
  }
  unsigned GetTypeQualifiers(lldb::opaque_compiler_type_t type) override {
    return 0;
  }
  CompilerType
  GetTypeForDecl(lldb::opaque_compiler_type_t opaque_decl) override {
    llvm_unreachable("GetTypeForDecl not implemented");
  }
  CompilerType GetBasicTypeFromAST(lldb::BasicType basic_type) override {
    return {};
  }
  const llvm::fltSemantics &GetFloatTypeSemantics(size_t byte_size,
                                                  lldb::Format format) override {
    // See: https://reviews.llvm.org/D67239. At this time of writing this API
    // is only used by DumpDataExtractor for the C type system.
    llvm_unreachable("GetFloatTypeSemantics not implemented.");
  }
  lldb::BasicType
  GetBasicTypeEnumeration(lldb::opaque_compiler_type_t type) override {
    return lldb::eBasicTypeInvalid;
  }
  uint32_t
  GetNumVirtualBaseClasses(lldb::opaque_compiler_type_t opaque_type) override {
    return 0;
  }
  CompilerType
  GetVirtualBaseClassAtIndex(lldb::opaque_compiler_type_t opaque_type,
                             size_t idx, uint32_t *bit_offset_ptr) override {
    return {};
  }
  bool
  ShouldTreatScalarValueAsAddress(lldb::opaque_compiler_type_t type) override;

  /// Lookup a child given a name. This function will match base class names
  /// and member names in \p type only, not descendants.
  llvm::Expected<uint32_t>
  GetIndexOfChildWithName(lldb::opaque_compiler_type_t type,
                          llvm::StringRef name, ExecutionContext *exe_ctx,
                          bool omit_empty_base_classes) override;

  CompilerType
  GetLValueReferenceType(lldb::opaque_compiler_type_t type) override {
    return {};
  }

  CompilerType
  GetRValueReferenceType(lldb::opaque_compiler_type_t type) override {
    return {};
  }

  CompilerType GetNonReferenceType(lldb::opaque_compiler_type_t type) override {
    return {};
  }

  CompilerType GetPointerDiffType(bool is_signed) override { return {}; }

  unsigned GetPtrAuthKey(lldb::opaque_compiler_type_t type) override;
  unsigned GetPtrAuthDiscriminator(lldb::opaque_compiler_type_t type) override;
  bool GetPtrAuthAddressDiversity(lldb::opaque_compiler_type_t type) override;

  llvm::Expected<CompilerType>
  GetDereferencedType(lldb::opaque_compiler_type_t type,
                      ExecutionContext *exe_ctx, std::string &deref_name,
                      uint32_t &deref_byte_size, int32_t &deref_byte_offset,
                      ValueObject *valobj, uint64_t &language_flags) override;

  /// \}
protected:
  /// Used in the logs.
  std::string m_description;
  /// The module this typesystem belongs to if any.
  Module *m_module = nullptr;
};

} // namespace lldb_private

namespace llvm {
raw_ostream &
operator<<(raw_ostream &os,
           lldb_private::TypeSystemSwift::NonTriviallyManagedReferenceKind k);
}

#endif
