#include "CIRGenTypes.h"

#include "CIRGenCXXABI.h"
#include "CIRGenCall.h"
#include "CIRGenFunctionInfo.h"
#include "CIRGenModule.h"
#include "mlir/IR/BuiltinTypes.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/GlobalDecl.h"
#include "clang/AST/MatrixUtils.h"
#include "clang/AST/Type.h"
#include "clang/Basic/TargetInfo.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "clang/CIR/MissingFeatures.h"

#include <cassert>

using namespace clang;
using namespace clang::CIRGen;

CIRGenTypes::CIRGenTypes(CIRGenModule &genModule)
    : cgm(genModule), astContext(genModule.getASTContext()),
      builder(cgm.getBuilder()), theCXXABI(cgm.getCXXABI()),
      theABIInfo(cgm.getTargetCIRGenInfo().getABIInfo()) {}

CIRGenTypes::~CIRGenTypes() {
  for (auto i = functionInfos.begin(), e = functionInfos.end(); i != e;)
    delete &*i++;
}

mlir::MLIRContext &CIRGenTypes::getMLIRContext() const {
  return *builder.getContext();
}

/// Return true if the specified type in a function parameter or result position
/// can be converted to a CIR type at this point. This boils down to being
/// whether it is complete, as well as whether we've temporarily deferred
/// expanding the type because we're in a recursive context.
bool CIRGenTypes::isFuncParamTypeConvertible(clang::QualType type) {
  // Some ABIs cannot have their member pointers represented in LLVM IR unless
  // certain circumstances have been reached, but in CIR we represent member
  // pointer types abstractly at this point so they are always convertible.
  if (type->getAs<MemberPointerType>())
    return true;

  // If this isn't a tag type, we can convert it.
  const TagType *tagType = type->getAs<TagType>();
  if (!tagType)
    return true;

  // Function types involving incomplete class types are problematic in MLIR.
  return !tagType->isIncompleteType();
}

/// Code to verify a given function type is complete, i.e. the return type and
/// all of the parameter types are complete. Also check to see if we are in a
/// RS_StructPointer context, and if so whether any struct types have been
/// pended. If so, we don't want to ask the ABI lowering code to handle a type
/// that cannot be converted to a CIR type.
bool CIRGenTypes::isFuncTypeConvertible(const FunctionType *ft) {
  if (!isFuncParamTypeConvertible(ft->getReturnType()))
    return false;

  if (const auto *fpt = dyn_cast<FunctionProtoType>(ft))
    for (unsigned i = 0, e = fpt->getNumParams(); i != e; i++)
      if (!isFuncParamTypeConvertible(fpt->getParamType(i)))
        return false;

  return true;
}

mlir::Type CIRGenTypes::convertFunctionTypeInternal(QualType qft) {
  assert(qft.isCanonical());
  const FunctionType *ft = cast<FunctionType>(qft.getTypePtr());

  // In classic codegen, if the function type depends on an incomplete type
  // (e.g. a struct or enum), it cannot lower the function type due to ABI
  // handling requirements and returns a placeholder. In CIR, ABI handling is
  // deferred until after codegen, and record types are identified by name, so
  // incomplete record type references in the function type will automatically
  // see the complete type once the record is defined. We can always produce a
  // proper function type here.

  const CIRGenFunctionInfo *fi;
  if (const auto *fpt = dyn_cast<FunctionProtoType>(ft)) {
    fi = &arrangeFreeFunctionType(
        CanQual<FunctionProtoType>::CreateUnsafe(QualType(fpt, 0)));
  } else {
    const FunctionNoProtoType *fnpt = cast<FunctionNoProtoType>(ft);
    fi = &arrangeFreeFunctionType(
        CanQual<FunctionNoProtoType>::CreateUnsafe(QualType(fnpt, 0)));
  }

  mlir::Type resultType = getFunctionType(*fi);

  return resultType;
}

// This is CIR's version of CodeGenTypes::addRecordTypeName. It isn't shareable
// because CIR has different uniquing requirements.
std::string CIRGenTypes::getRecordTypeName(const clang::RecordDecl *recordDecl,
                                           StringRef suffix) {
  llvm::SmallString<256> typeName;
  llvm::raw_svector_ostream outStream(typeName);

  PrintingPolicy policy = recordDecl->getASTContext().getPrintingPolicy();
  policy.SuppressInlineNamespace =
      llvm::to_underlying(PrintingPolicy::SuppressInlineNamespaceMode::None);
  policy.AlwaysIncludeTypeForTemplateArgument = true;
  policy.PrintAsCanonical = true;
  policy.SuppressTagKeyword = true;
  // The template arguments of enclosing specializations can be enormous, and
  // the name is made unique regardless.
  policy.SuppressTemplateArgsInScope = true;

  if (recordDecl->getIdentifier())
    QualType(astContext.getCanonicalTagType(recordDecl))
        .print(outStream, policy);
  else if (auto *typedefNameDecl = recordDecl->getTypedefNameForAnonDecl())
    typedefNameDecl->printQualifiedName(outStream, policy);
  else
    outStream << builder.getUniqueAnonRecordName();

  if (!suffix.empty())
    outStream << suffix;

  return builder.getUniqueRecordName(std::string(typeName));
}

/// Return true if the specified type is already completely laid out.
bool CIRGenTypes::isRecordLayoutComplete(const Type *ty) const {
  const auto it = recordDeclTypes.find(ty);
  return it != recordDeclTypes.end() && it->second.isComplete();
}

// We have multiple forms of this function that call each other, so we need to
// declare one in advance.
static bool
isSafeToConvert(QualType qt, CIRGenTypes &cgt,
                llvm::SmallPtrSetImpl<const RecordDecl *> &alreadyChecked);

/// Return true if it is safe to convert the specified record decl to CIR and
/// lay it out, false if doing so would cause us to get into a recursive
/// compilation mess.
static bool
isSafeToConvert(const RecordDecl *rd, CIRGenTypes &cgt,
                llvm::SmallPtrSetImpl<const RecordDecl *> &alreadyChecked) {
  // If we have already checked this type (maybe the same type is used by-value
  // multiple times in multiple record fields, don't check again.
  if (!alreadyChecked.insert(rd).second)
    return true;

  assert(rd->isCompleteDefinition() &&
         "Expect RecordDecl to be CompleteDefinition");
  const Type *key = cgt.getASTContext().getCanonicalTagType(rd).getTypePtr();

  // If this type is already laid out, converting it is a noop.
  if (cgt.isRecordLayoutComplete(key))
    return true;

  // Check the cross-call cache. This avoids redundant recursive field walks
  // for the same record types across different convertRecordDeclType calls
  // during a single layout phase.
  if (cgt.isCachedSafeToConvert(key))
    return true;

  // If this type is currently being laid out, we can't recursively compile it.
  if (cgt.isRecordBeingLaidOut(key))
    return false;

  // If this type would require laying out bases that are currently being laid
  // out, don't do it.  This includes virtual base classes which get laid out
  // when a class is translated, even though they aren't embedded by-value into
  // the class.
  if (const CXXRecordDecl *crd = dyn_cast<CXXRecordDecl>(rd)) {
    for (const clang::CXXBaseSpecifier &i : crd->bases())
      if (!isSafeToConvert(i.getType()
                               ->castAs<RecordType>()
                               ->getDecl()
                               ->getDefinitionOrSelf(),
                           cgt, alreadyChecked))
        return false;
  }

  // If this type would require laying out members that are currently being laid
  // out, don't do it.
  for (const FieldDecl *field : rd->fields())
    if (!isSafeToConvert(field->getType(), cgt, alreadyChecked))
      return false;

  // Cache the positive result. This will be cleared when recordsBeingLaidOut
  // changes.
  cgt.cacheSafeToConvert(key);

  // If there are no problems, lets do it.
  return true;
}

/// Return true if it is safe to convert this field type, which requires the
/// record elements contained by-value to all be recursively safe to convert.
static bool
isSafeToConvert(QualType qt, CIRGenTypes &cgt,
                llvm::SmallPtrSetImpl<const RecordDecl *> &alreadyChecked) {
  // Strip off atomic type sugar.
  if (const auto *at = qt->getAs<AtomicType>())
    qt = at->getValueType();

  // If this is a record, check it.
  if (const auto *rd = qt->getAsRecordDecl())
    return isSafeToConvert(rd, cgt, alreadyChecked);

  // If this is an array, check the elements, which are embedded inline.
  if (const auto *at = cgt.getASTContext().getAsArrayType(qt))
    return isSafeToConvert(at->getElementType(), cgt, alreadyChecked);

  // Otherwise, there is no concern about transforming this. We only care about
  // things that are contained by-value in a record that can have another
  // record as a member.
  return true;
}

// Return true if it is safe to convert the specified record decl to CIR and lay
// it out, false if doing so would cause us to get into a recursive compilation
// mess.
static bool isSafeToConvert(const RecordDecl *rd, CIRGenTypes &cgt) {
  // If no records are being laid out, we can certainly do this one.
  if (cgt.noRecordsBeingLaidOut())
    return true;

  llvm::SmallPtrSet<const RecordDecl *, 16> alreadyChecked;
  return isSafeToConvert(rd, cgt, alreadyChecked);
}

bool CIRGenModule::isPaddedAtomicType(QualType type) {
  return isPaddedAtomicType(type->castAs<AtomicType>());
}

bool CIRGenModule::isPaddedAtomicType(const AtomicType *type) {
  return astContext.getTypeSize(type) !=
         astContext.getTypeSize(type->getValueType());
}

/// Lay out a tagged decl type like struct or union.
mlir::Type CIRGenTypes::convertRecordDeclType(const clang::RecordDecl *rd) {
  // TagDecl's are not necessarily unique, instead use the (clang) type
  // connected to the decl.
  const Type *key = astContext.getCanonicalTagType(rd).getTypePtr();
  cir::RecordType entry = recordDeclTypes[key];

  // If we don't have an entry for this record yet, create one.
  // We create an incomplete type initially. If `rd` is complete, we will
  // add the members below.
  if (!entry) {
    auto name = getRecordTypeName(rd, "");
    entry = builder.getIncompleteRecordTy(name, rd);
    recordDeclTypes[key] = entry;
  }

  rd = rd->getDefinition();
  if (!rd || !rd->isCompleteDefinition() || entry.isComplete())
    return entry;

  // If converting this type would cause us to infinitely loop, don't do it!
  if (!isSafeToConvert(rd, *this)) {
    deferredRecords.push_back(rd);
    return entry;
  }

  // Okay, this is a definition of a type. Compile the implementation now.
  bool insertResult = recordsBeingLaidOut.insert(key).second;
  (void)insertResult;
  assert(insertResult && "isSafeToCovert() should have caught this.");

  // Invalidate the safety cache since recordsBeingLaidOut changed.
  safeToConvertCache.clear();

  // Force conversion of non-virtual base classes recursively.
  if (const auto *cxxRecordDecl = dyn_cast<CXXRecordDecl>(rd)) {
    for (const auto &base : cxxRecordDecl->bases()) {
      if (base.isVirtual())
        continue;
      convertRecordDeclType(base.getType()->castAsRecordDecl());
    }
  }

  // Layout fields.
  std::unique_ptr<CIRGenRecordLayout> layout = computeRecordLayout(rd, &entry);
  recordDeclTypes[key] = entry;
  cirGenRecordLayouts[key] = std::move(layout);

  // We're done laying out this record.
  bool eraseResult = recordsBeingLaidOut.erase(key);
  (void)eraseResult;
  assert(eraseResult && "record not in RecordsBeingLaidOut set?");

  // Invalidate the safety cache since recordsBeingLaidOut changed.
  safeToConvertCache.clear();

  // If we're done converting the outer-most record, then convert any deferred
  // records as well.
  if (recordsBeingLaidOut.empty())
    while (!deferredRecords.empty())
      convertRecordDeclType(deferredRecords.pop_back_val());

  return entry;
}

static cir::VectorAbiKind getCIRVectorAbiKind(clang::VectorKind kind) {
  switch (kind) {
  case VectorKind::SveFixedLengthData:
    return cir::VectorAbiKind::SVEData;
  case VectorKind::SveFixedLengthPredicate:
    return cir::VectorAbiKind::SVEPredicate;
  default:
    // Most vector kinds aren't needed during code generation. RISC-V vector
    // kinds will be needed for ABI lowering.
    assert(!cir::MissingFeatures::riscvVectorKinds());
    return cir::VectorAbiKind::Generic;
  }
}

mlir::Type CIRGenTypes::convertType(QualType type) {
  type = astContext.getCanonicalType(type);
  const Type *ty = type.getTypePtr();

  if (astContext.getLangOpts().CUDAIsDevice) {
    if (type->isCUDADeviceBuiltinSurfaceType()) {
      if (mlir::Type ty =
              cgm.getTargetCIRGenInfo().getCUDADeviceBuiltinSurfaceDeviceType())
        return ty;
    } else if (type->isCUDADeviceBuiltinTextureType()) {
      if (mlir::Type ty =
              cgm.getTargetCIRGenInfo().getCUDADeviceBuiltinTextureDeviceType())
        return ty;

      assert(!cir::MissingFeatures::cudaTextureType());
    }
  }

  // Process record types before the type cache lookup.
  if (const auto *recordType = dyn_cast<RecordType>(type))
    return convertRecordDeclType(recordType->getDecl()->getDefinitionOrSelf());

  // Has the type already been processed?
  TypeCacheTy::iterator tci = typeCache.find(ty);
  if (tci != typeCache.end())
    return tci->second;

  // For types that haven't been implemented yet or are otherwise unsupported,
  // report an error and return 'int'.

  mlir::Type resultType = nullptr;
  switch (ty->getTypeClass()) {
  case Type::Record:
    llvm_unreachable("Should have been handled above");

  case Type::Builtin: {
    switch (cast<BuiltinType>(ty)->getKind()) {
    // void
    case BuiltinType::Void:
      resultType = cgm.voidTy;
      break;

    // bool
    case BuiltinType::Bool:
      resultType = cir::BoolType::get(&getMLIRContext());
      break;

    // Signed integral types.
    case BuiltinType::Char_S:
    case BuiltinType::Int:
    case BuiltinType::Int128:
    case BuiltinType::Long:
    case BuiltinType::LongLong:
    case BuiltinType::SChar:
    case BuiltinType::Short:
    case BuiltinType::WChar_S:
    case BuiltinType::Accum:
    case BuiltinType::Fract:
    case BuiltinType::LongAccum:
    case BuiltinType::LongFract:
    case BuiltinType::ShortAccum:
    case BuiltinType::ShortFract:
    // Saturated signed types.
    case BuiltinType::SatAccum:
    case BuiltinType::SatFract:
    case BuiltinType::SatLongAccum:
    case BuiltinType::SatLongFract:
    case BuiltinType::SatShortAccum:
    case BuiltinType::SatShortFract:
      resultType =
          cir::IntType::get(&getMLIRContext(), astContext.getTypeSize(ty),
                            /*isSigned=*/true);
      break;

      // SVE data and predicate types.
#define SVE_VECTOR_TYPE(Name, MangledName, Id, SingletonId)                    \
  case BuiltinType::Id:
#define SVE_PREDICATE_TYPE(Name, MangledName, Id, SingletonId)                 \
  case BuiltinType::Id:
#include "clang/Basic/AArch64ACLETypes.def"
      {
        ASTContext::BuiltinVectorTypeInfo info =
            astContext.getBuiltinVectorTypeInfo(cast<BuiltinType>(ty));
        // A predicate holds one bit per lane.
        bool isPredicate = info.ElementType->isBooleanType();
        mlir::Type eltTy =
            isPredicate ? builder.getUIntNTy(1) : convertType(info.ElementType);
        auto vecTy =
            cir::VectorType::get(eltTy, info.EC,
                                 isPredicate ? cir::VectorAbiKind::SVEPredicate
                                             : cir::VectorAbiKind::SVEData);
        if (info.NumVectors == 1)
          resultType = vecTy;
        else
          resultType = cir::SveTupleType::get(vecTy, info.NumVectors);
        break;
      }

    case BuiltinType::SveCount:
      resultType = cir::SveCountType::get(&getMLIRContext());
      break;

    // Unsigned integral types.
    case BuiltinType::Char8:
    case BuiltinType::Char16:
    case BuiltinType::Char32:
    case BuiltinType::Char_U:
    case BuiltinType::UChar:
    case BuiltinType::UInt:
    case BuiltinType::UInt128:
    case BuiltinType::ULong:
    case BuiltinType::ULongLong:
    case BuiltinType::UShort:
    case BuiltinType::WChar_U:
    case BuiltinType::UAccum:
    case BuiltinType::UFract:
    case BuiltinType::ULongAccum:
    case BuiltinType::ULongFract:
    case BuiltinType::UShortAccum:
    case BuiltinType::UShortFract:
    // Saturated unsigned types.
    case BuiltinType::SatUAccum:
    case BuiltinType::SatUFract:
    case BuiltinType::SatULongAccum:
    case BuiltinType::SatULongFract:
    case BuiltinType::SatUShortAccum:
    case BuiltinType::SatUShortFract:
      resultType =
          cir::IntType::get(&getMLIRContext(), astContext.getTypeSize(ty),
                            /*isSigned=*/false);
      break;

    // Floating-point types
    case BuiltinType::Float16:
      resultType = cgm.fP16Ty;
      break;
    case BuiltinType::Half:
      resultType = cgm.fP16Ty;
      break;
    case BuiltinType::BFloat16:
      resultType = cgm.bFloat16Ty;
      break;
    case BuiltinType::MFloat8:
      resultType = cgm.mFloat8Ty;
      break;
    case BuiltinType::Float:
      assert(&astContext.getFloatTypeSemantics(type) ==
                 &llvm::APFloat::IEEEsingle() &&
             "ClangIR NYI: 'float' in a format other than IEEE 32-bit");
      resultType = cgm.floatTy;
      break;
    case BuiltinType::Double:
      assert(&astContext.getFloatTypeSemantics(type) ==
                 &llvm::APFloat::IEEEdouble() &&
             "ClangIR NYI: 'double' in a format other than IEEE 64-bit");
      resultType = cgm.doubleTy;
      break;
    case BuiltinType::LongDouble:
      resultType =
          builder.getLongDoubleTy(astContext.getFloatTypeSemantics(type));
      break;
    case BuiltinType::Float128:
      resultType = cgm.fP128Ty;
      break;
    case BuiltinType::Ibm128:
      cgm.errorNYI(SourceLocation(), "processing of built-in type", type);
      resultType = cgm.sInt32Ty;
      break;

    case BuiltinType::NullPtr:
      // Add proper CIR type for it? this looks mostly useful for sema related
      // things (like for overloads accepting void), for now, given that
      // `sizeof(std::nullptr_t)` is equal to `sizeof(void *)`, model
      // std::nullptr_t as !cir.ptr<!void>
      resultType = builder.getVoidPtrTy();
      break;

#define AMDGPU_OPAQUE_PTR_TYPE(Name, Id, SingletonId, Width, Align, AS)        \
  case BuiltinType::Id: {                                                      \
    if (BuiltinType::Id == BuiltinType::AMDGPUTexture) {                       \
      resultType = cir::VectorType::getFixed(builder.getSInt32Ty(), 8);        \
    } else {                                                                   \
      resultType = builder.getPointerTo(                                       \
          cgm.voidTy,                                                          \
          cir::TargetAddressSpaceAttr::get(&getMLIRContext(), AS));            \
    }                                                                          \
    break;                                                                     \
  }
#define AMDGPU_NAMED_BARRIER_TYPE(Name, Id, SingletonId, Width, Align, Scope)  \
  case BuiltinType::Id:                                                        \
    llvm_unreachable("NYI");
#define AMDGPU_TYPE(Name, Id, SingletonId, Width, Align)                       \
  case BuiltinType::Id:                                                        \
    llvm_unreachable("NYI");
#include "clang/Basic/AMDGPUTypes.def"

    default:
      cgm.errorNYI(SourceLocation(), "processing of built-in type", type);
      resultType = cgm.sInt32Ty;
      break;
    }
    break;
  }

  case Type::Complex: {
    const auto *ct = cast<clang::ComplexType>(ty);
    mlir::Type elementTy = convertType(ct->getElementType());
    resultType = cir::ComplexType::get(elementTy);
    break;
  }

  case Type::LValueReference:
  case Type::RValueReference: {
    const ReferenceType *refTy = cast<ReferenceType>(ty);
    QualType elemTy = refTy->getPointeeType();
    auto pointeeType = convertTypeForMem(elemTy);
    resultType =
        builder.getPointerTo(pointeeType, getPointerAddressSpace(elemTy));
    assert(resultType && "Cannot get pointer type?");
    break;
  }

  case Type::Pointer: {
    const PointerType *ptrTy = cast<PointerType>(ty);
    QualType elemTy = ptrTy->getPointeeType();
    mlir::Type pointeeType = convertType(elemTy);

    resultType =
        builder.getPointerTo(pointeeType, getPointerAddressSpace(elemTy));
    break;
  }

  case Type::VariableArray: {
    const VariableArrayType *a = cast<VariableArrayType>(ty);
    // CVR index qualifiers are ONLY valid on parameter arrays, which are
    // automatically decayed to pointer, so they can't reach here.  All other
    // uses (outside of a top-level function parameter) is rejected by Sema, so
    // we don't have to worry about these reaching here.
    assert(a->getIndexTypeCVRQualifiers() == 0 &&
           "Parameter types cannot make it here");
    // VLAs resolve to the innermost element type; this matches
    // the return of alloca, and there isn't any obviously better choice.
    resultType = convertTypeForMem(a->getElementType());
    break;
  }

  case Type::IncompleteArray: {
    const IncompleteArrayType *arrTy = cast<IncompleteArrayType>(ty);
    // CVR index qualifiers are ONLY valid on parameter arrays, which are
    // automatically decayed to pointer, so they can't reach here.  All other
    // uses (outside of a top-level function parameter) is rejected by Sema, so
    // we don't have to worry about these reaching here.
    assert(arrTy->getIndexTypeCVRQualifiers() == 0 &&
           "Parameter types cannot make it here");
    mlir::Type elemTy = convertTypeForMem(arrTy->getElementType());
    // int X[] -> [0 x int], unless the element type is not sized.  If it is
    // unsized (e.g. an incomplete record) just use [0 x i8].
    if (!cir::isSized(elemTy)) {
      elemTy = cgm.sInt8Ty;
    }

    resultType = cir::ArrayType::get(elemTy, 0);
    break;
  }

  case Type::ConstantArray: {
    const ConstantArrayType *arrTy = cast<ConstantArrayType>(ty);
    mlir::Type elemTy = convertTypeForMem(arrTy->getElementType());
    // In classic codegen, arrays of unsized types which it assumes are "arrays
    // of undefined struct type" are lowered to arrays of i8 "just to have a
    // concrete type", but in CIR, we can get here with abstract types like
    // !cir.method and !cir.data_member, so we just create an array of the type
    // and handle it during lowering if we still don't have a sized type.
    resultType = cir::ArrayType::get(elemTy, arrTy->getSize().getZExtValue());
    break;
  }

  case Type::ExtVector:
  case Type::Vector: {
    const VectorType *vec = cast<VectorType>(ty);
    const mlir::Type elemTy = convertType(vec->getElementType());
    resultType =
        cir::VectorType::getFixed(elemTy, vec->getNumElements(),
                                  getCIRVectorAbiKind(vec->getVectorKind()));
    break;
  }

  case Type::ConstantMatrix: {
    const ConstantMatrixType *mt = cast<ConstantMatrixType>(ty);
    const mlir::Type elemTy = convertType(mt->getElementType());
    resultType =
        cir::MatrixType::get(elemTy, mt->getNumRows(), mt->getNumColumns());
    break;
  }

  case Type::Enum: {
    const auto *ed = ty->castAsEnumDecl();
    if (auto integerType = ed->getIntegerType(); !integerType.isNull())
      return convertType(integerType);
    // Return a placeholder 'i32' type.  This can be changed later when the
    // type is defined (see UpdateCompletedType), but is likely to be the
    // "right" answer.
    resultType = cgm.uInt32Ty;
    break;
  }

  case Type::MemberPointer: {
    const auto *mpt = cast<MemberPointerType>(ty);

    NestedNameSpecifier mptNNS = mpt->getQualifier();
    auto clsTy = mlir::cast<cir::RecordType>(
        convertType(QualType(mptNNS.getAsType(), 0)));
    if (mpt->isMemberDataPointer()) {
      mlir::Type memberTy = convertType(mpt->getPointeeType());
      resultType = cir::DataMemberType::get(memberTy, clsTy);
    } else {
      auto memberFuncTy = getFunctionType(cgm.getTypes().arrangeCXXMethodType(
          mptNNS.getAsRecordDecl(),
          mpt->getPointeeType()->getAs<clang::FunctionProtoType>(),
          /*methodDecl=*/nullptr));
      resultType = cir::MethodType::get(memberFuncTy, clsTy);
    }
    break;
  }

  case Type::FunctionNoProto:
  case Type::FunctionProto:
    resultType = convertFunctionTypeInternal(type);
    break;

  case Type::BitInt: {
    const auto *bitIntTy = cast<BitIntType>(type);
    unsigned numBits = bitIntTy->getNumBits();
    assert(numBits <= cir::IntType::maxBitwidth() &&
           "_BitInt width exceeds CIR IntType maximum");
    resultType =
        cir::IntType::get(&getMLIRContext(), numBits, bitIntTy->isSigned(),
                          /*isBitInt=*/true);
    break;
  }

  case Type::Atomic: {
    QualType valueType = cast<AtomicType>(ty)->getValueType();
    resultType = convertTypeForMem(valueType);

    // Pad out to the inflated size if necessary.
    uint64_t valueSize = astContext.getTypeSize(valueType);
    uint64_t atomicSize = astContext.getTypeSize(ty);
    if (valueSize != atomicSize) {
      assert(valueSize < atomicSize);
      auto paddingArray =
          cir::ArrayType::get(cgm.sInt8Ty, (atomicSize - valueSize) / 8);
      mlir::Type elements[] = {resultType, paddingArray};
      cir::RecordMemberKind kinds[] = {cir::RecordMemberKind::Data,
                                       cir::RecordMemberKind::Pad};
      resultType =
          cir::StructType::get(&getMLIRContext(), /*members=*/elements,
                               /*packed=*/false, /*is_class=*/false, kinds);
    }

    break;
  }

  default:
    cgm.errorNYI(SourceLocation(), "processing of type",
                 type->getTypeClassName());
    resultType = cgm.sInt32Ty;
    break;
  }

  assert(resultType && "Type conversion not yet implemented");

  typeCache[ty] = resultType;
  return resultType;
}

mlir::Type CIRGenTypes::convertTypeForMem(clang::QualType qualType,
                                          bool forBitField) {
  if (astContext.getLangOpts().HLSL && qualType->isConstantMatrixType()) {
    if (isMatrixRowMajor(astContext.getLangOpts(), qualType)) {
      cgm.errorNYI("convertTypeForMem: HLSL & Matrix row major");
    }
  }

  mlir::Type convertedType = convertType(qualType);

  assert(!forBitField && "Bit fields NYI");

  // If this is a bit-precise integer type in a bitfield representation, map
  // this integer to the target-specified size.
  if (forBitField && qualType->isBitIntType())
    assert(!qualType->isBitIntType() && "Bit field with type _BitInt NYI");

  return convertedType;
}

/// Return record layout info for the given record decl.
const CIRGenRecordLayout &
CIRGenTypes::getCIRGenRecordLayout(const RecordDecl *rd) {
  const auto *key = astContext.getCanonicalTagType(rd).getTypePtr();

  // If we have already computed the layout, return it.
  auto it = cirGenRecordLayouts.find(key);
  if (it != cirGenRecordLayouts.end())
    return *it->second;

  // Compute the type information.
  convertRecordDeclType(rd);

  // Now try again.
  it = cirGenRecordLayouts.find(key);

  assert(it != cirGenRecordLayouts.end() &&
         "Unable to find record layout information for type");
  return *it->second;
}

bool CIRGenTypes::isZeroInitializable(clang::QualType t) {
  if (t->getAs<PointerType>() || t->isNullPtrType())
    return astContext.getTargetNullPointerValue(t) == 0;

  if (const auto *at = astContext.getAsArrayType(t)) {
    if (isa<IncompleteArrayType>(at))
      return true;

    if (const auto *cat = dyn_cast<ConstantArrayType>(at))
      if (astContext.getConstantArrayElementCount(cat) == 0)
        return true;

    t = astContext.getBaseElementType(t);
  }

  if (const auto *rd = t->getAsRecordDecl())
    return isZeroInitializable(rd);

  if (const auto *mpt = t->getAs<MemberPointerType>())
    return theCXXABI.isZeroInitializable(mpt);

  if (t->getAs<HLSLInlineSpirvType>())
    cgm.errorNYI(SourceLocation(),
                 "isZeroInitializable for HLSLInlineSpirvType");

  return true;
}

bool CIRGenTypes::isZeroInitializable(const RecordDecl *rd) {
  return getCIRGenRecordLayout(rd).isZeroInitializable();
}

bool CIRGenTypes::isPointerZeroInitializable(clang::QualType t) {
  assert((t->isAnyPointerType() || t->isBlockPointerType() ||
          t->isNullPtrType()) &&
         "Invalid type");
  return isZeroInitializable(t);
}

cir::CallingConv
CIRGenTypes::clangCallConvToCIRCallConv(clang::CallingConv cc) {
  switch (cc) {
  case CC_C:
    // SPIR/SPIR-V lowers the default CC to spir_func, not plain C.
    if (cgm.getTriple().isSPIROrSPIRV())
      return cir::CallingConv::SpirFunction;
    return cir::CallingConv::C;
  case CC_X86RegCall:
    if (cgm.getTriple().getArch() == llvm::Triple::x86)
      break;
    return cir::CallingConv::X86_RegCall;
  case CC_Win64:
    return cir::CallingConv::Win64;
  case CC_X86_64SysV:
    return cir::CallingConv::X86_64_SysV;
  case CC_X86VectorCall:
    if (cgm.getTriple().getArch() == llvm::Triple::x86)
      break;
    return cir::CallingConv::X86_VectorCall;
  case CC_AArch64VectorCall:
    return cir::CallingConv::AArch64VectorCall;
  case CC_DeviceKernel:
    return cgm.getTargetCIRGenInfo().getDeviceKernelCallingConv();
  case CC_PreserveMost:
    return cir::CallingConv::PreserveMost;
  case CC_PreserveAll:
    return cir::CallingConv::PreserveAll;
  case CC_PreserveNone:
    return cir::CallingConv::PreserveNone;
  default:
    break;
  }
  // TODO(cir): Support the remaining target-specific calling conventions.
  cgm.errorNYI(SourceLocation(), "calling convention",
               FunctionType::getNameForCallConv(cc));
  return cir::CallingConv::C;
}

/// Whether a by-value ABI type is `_Atomic` or contains an `_Atomic` member.
/// Pointers and references are not walked: `_Atomic(T)*` is just a pointer.
static bool typeContainsAtomicForABI(QualType ty, ASTContext &ctx) {
  ty = ty.getCanonicalType().getUnqualifiedType();
  if (ty->isAtomicType())
    return true;

  if (const ArrayType *arrayTy = ctx.getAsArrayType(ty))
    return typeContainsAtomicForABI(arrayTy->getElementType(), ctx);

  const RecordDecl *rd = ty->getAsRecordDecl();
  if (!rd || !rd->getDefinition())
    return false;

  if (const CXXRecordDecl *cxxRD = dyn_cast<CXXRecordDecl>(rd)) {
    for (const CXXBaseSpecifier &base : cxxRD->bases())
      if (typeContainsAtomicForABI(base.getType(), ctx))
        return true;
  }

  for (const FieldDecl *field : rd->fields())
    if (typeContainsAtomicForABI(field->getType(), ctx))
      return true;
  return false;
}

const CIRGenFunctionInfo &CIRGenTypes::arrangeCIRFunctionInfo(
    CanQualType returnType, bool isInstanceMethod,
    llvm::ArrayRef<CanQualType> argTypes, FunctionType::ExtInfo info,
    RequiredArgs required) {
  assert(llvm::all_of(argTypes,
                      [](CanQualType t) { return t.isCanonicalAsParam(); }));
  auto containsAtomic = [&](CanQualType t) {
    return typeContainsAtomicForABI(t, astContext);
  };
  if (containsAtomic(returnType) || llvm::any_of(argTypes, containsAtomic))
    cgm.errorNYI("passing or returning atomic types");
  // Lookup or create unique function info.
  llvm::FoldingSetNodeID id;
  CIRGenFunctionInfo::Profile(id, isInstanceMethod, info, required, returnType,
                              argTypes);

  llvm::FoldingSetInsertToken insertToken;
  CIRGenFunctionInfo *fi = functionInfos.lookup(id, insertToken);
  if (fi) {
    // We found a matching function info based on id. These asserts verify that
    // it really is a match.
    assert(
        fi->getReturnType() == returnType &&
        std::equal(fi->argTypesBegin(), fi->argTypesEnd(), argTypes.begin()) &&
        "Bad match based on CIRGenFunctionInfo folding set id");
    return *fi;
  }

  cir::CallingConv cirCC = clangCallConvToCIRCallConv(info.getCC());

  // Construction the function info. We co-allocate the ArgInfos.
  fi = CIRGenFunctionInfo::create(cirCC, info, isInstanceMethod, returnType,
                                  argTypes, required);
  functionInfos.insert(fi, insertToken);

  return *fi;
}

const CIRGenFunctionInfo &
CIRGenTypes::arrangeDeviceKernelCallerDeclaration(QualType resultType,
                                                  const FunctionArgList &args) {
  SmallVector<CanQualType, 16> argTypes;
  for (const VarDecl *arg : args)
    argTypes.push_back(astContext.getCanonicalParamType(arg->getType()));

  // Classic CodeGen passes FnInfoOpts::None here; that is the no-op case, so
  // nothing is needed even once CIR models FnInfoOpts.
  return arrangeCIRFunctionInfo(
      resultType->getCanonicalTypeUnqualified(), /*isInstanceMethod=*/false,
      argTypes, FunctionType::ExtInfo(CC_DeviceKernel), RequiredArgs::All);
}

const CIRGenFunctionInfo &CIRGenTypes::arrangeGlobalDeclaration(GlobalDecl gd) {
  assert(!dyn_cast<ObjCMethodDecl>(gd.getDecl()) &&
         "This is reported as a FIXME in LLVM codegen");
  const auto *fd = cast<FunctionDecl>(gd.getDecl());

  if (isa<CXXConstructorDecl>(gd.getDecl()) ||
      isa<CXXDestructorDecl>(gd.getDecl()))
    return arrangeCXXStructorDeclaration(gd);

  return arrangeFunctionDeclaration(fd);
}

// When we find the full definition for a TagDecl, replace the 'opaque' type we
// previously made for it if applicable.
void CIRGenTypes::updateCompletedType(const TagDecl *td) {
  // If this is an enum being completed, then we flush all non-struct types
  // from the cache. This allows function types and other things that may be
  // derived from the enum to be recomputed.
  if ([[maybe_unused]] const auto *ed = dyn_cast<EnumDecl>(td)) {
    // Classic codegen clears the type cache if it contains an entry for this
    // enum type that doesn't use i32 as the underlying type, but I can't find
    // a test case that meets that condition. C++ doesn't allow forward
    // declaration of enums, and C doesn't allow an incomplete forward
    // declaration with a non-default type.
    assert(
        !typeCache.count(
            ed->getASTContext().getCanonicalTagType(ed)->getTypePtr()) ||
        (convertType(ed->getIntegerType()) ==
         typeCache[ed->getASTContext().getCanonicalTagType(ed)->getTypePtr()]));
    // If necessary, provide the full definition of a type only used with a
    // declaration so far.
    assert(!cir::MissingFeatures::generateDebugInfo());
    return;
  }

  // If we completed a RecordDecl that we previously used and converted to an
  // anonymous type, then go ahead and complete it now.
  const auto *rd = cast<RecordDecl>(td);
  if (rd->isDependentType())
    return;

  // Only complete if we converted it already. If we haven't converted it yet,
  // we'll just do it lazily.
  if (recordDeclTypes.count(astContext.getCanonicalTagType(rd).getTypePtr()))
    convertRecordDeclType(rd);

  // If necessary, provide the full definition of a type only used with a
  // declaration so far.
  assert(!cir::MissingFeatures::generateDebugInfo());
}

mlir::ptr::MemorySpaceAttrInterface
CIRGenTypes::getPointerAddressSpace(clang::QualType pointeeTy) const {
  // An explicit source address space is carried directly.
  if (pointeeTy.getAddressSpace() != LangAS::Default)
    return cir::toCIRAddressSpaceAttr(getMLIRContext(),
                                      pointeeTy.getAddressSpace());

  // Resolve a default-address-space pointee through getTargetAddressSpace, as
  // classic CodeGen does. This is only non-zero for languages that default to
  // a non-default address space (e.g. generic for SYCL device data), and uses
  // the program address space for functions.
  unsigned targetAS = getTargetAddressSpace(pointeeTy);
  if (targetAS == 0)
    return {};
  return cir::TargetAddressSpaceAttr::get(&getMLIRContext(), targetAS);
}

unsigned CIRGenTypes::getTargetAddressSpace(QualType ty) const {
  // Return the address space for the type. If the type is a
  // function type without an address space qualifier, the
  // program address space is used. Otherwise, the target picks
  // the best address space based on the type information
  return ty->isFunctionType() && !ty.hasAddressSpace()
             ? cgm.getDataLayout().getProgramAddressSpace()
             : getASTContext().getTargetAddressSpace(ty.getAddressSpace());
}
