//===- LLVMAttrs.cpp - LLVM Attributes registration -----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the attribute details for the LLVM IR dialect in MLIR.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Ptr/IR/PtrEnums.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/ErrorHandling.h"

using namespace mlir;
using namespace mlir::LLVM;

/// Parses DWARF expression arguments with respect to the DWARF operation
/// opcode. Some DWARF expression operations have a specific number of operands
/// and may appear in a textual form.
static ParseResult parseExpressionArg(AsmParser &parser, uint64_t opcode,
                                      SmallVector<uint64_t> &args);

/// Prints DWARF expression arguments with respect to the specific DWARF
/// operation. Some operands are printed in their textual form.
static void printExpressionArg(AsmPrinter &printer, uint64_t opcode,
                               ArrayRef<uint64_t> args);

/// Parses a source language from either the historical inline `DW_LANG_*`
/// syntax or a nested `DISourceLanguageNameAttr`.
static ParseResult parseSourceLanguage(AsmParser &parser,
                                       DISourceLanguageNameAttr &language);

/// Prints an unversioned source language without a dialect using the
/// historical inline `DW_LANG_*` syntax. All other source languages are
/// printed as a nested `DISourceLanguageNameAttr`.
static void printSourceLanguage(AsmPrinter &printer,
                                DISourceLanguageNameAttr language);

/// Parses a module flag value. Untyped integer literals are i32 and untyped
/// `true` and `false` are i1.
static ParseResult parseModuleFlagValue(AsmParser &parser, Attribute &value);

/// Prints a module flag value. Integers always carry their type.
static void printModuleFlagValue(AsmPrinter &printer, Attribute value);

#include "mlir/Dialect/LLVMIR/LLVMAttrInterfaces.cpp.inc"
#include "mlir/Dialect/LLVMIR/LLVMOpsEnums.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "mlir/Dialect/LLVMIR/LLVMOpsAttrDefs.cpp.inc"

//===----------------------------------------------------------------------===//
// AddressSpaceAttr
//===----------------------------------------------------------------------===//

/// Checks whether the given type is an LLVM type that can be loaded or stored.
bool LLVM::detail::isValidLoadStoreImpl(
    Type type, ptr::AtomicOrdering ordering, std::optional<int64_t> alignment,
    const ::mlir::DataLayout *dataLayout,
    function_ref<InFlightDiagnostic()> emitError) {
  if (!isLoadableType(type)) {
    if (emitError)
      emitError() << "type must be LLVM type with size, but got " << type;
    return false;
  }
  if (ordering == ptr::AtomicOrdering::not_atomic)
    return true;

  // To check atomic validity we need a datalayout.
  if (!dataLayout) {
    if (emitError)
      emitError() << "expected a valid data layout";
    return false;
  }
  if (!isTypeCompatibleWithAtomicOp(type, *dataLayout)) {
    if (emitError)
      emitError() << "unsupported type " << type << " for atomic access";
    return false;
  }
  return true;
}

bool AddressSpaceAttr::isValidLoad(
    Type type, ptr::AtomicOrdering ordering, std::optional<int64_t> alignment,
    const ::mlir::DataLayout *dataLayout,
    function_ref<InFlightDiagnostic()> emitError) const {
  return detail::isValidLoadStoreImpl(type, ordering, alignment, dataLayout,
                                      emitError);
}

bool AddressSpaceAttr::isValidStore(
    Type type, ptr::AtomicOrdering ordering, std::optional<int64_t> alignment,
    const ::mlir::DataLayout *dataLayout,
    function_ref<InFlightDiagnostic()> emitError) const {
  return detail::isValidLoadStoreImpl(type, ordering, alignment, dataLayout,
                                      emitError);
}

bool AddressSpaceAttr::isValidAtomicOp(
    ptr::AtomicBinOp op, Type type, ptr::AtomicOrdering ordering,
    std::optional<int64_t> alignment, const ::mlir::DataLayout *dataLayout,
    function_ref<InFlightDiagnostic()> emitError) const {
  // TODO: update this method once `ptr.atomic_rmw` is implemented.
  assert(false && "unimplemented, see TODO in the source.");
  return false;
}

bool AddressSpaceAttr::isValidAtomicXchg(
    Type type, ptr::AtomicOrdering successOrdering,
    ptr::AtomicOrdering failureOrdering, std::optional<int64_t> alignment,
    const ::mlir::DataLayout *dataLayout,
    function_ref<InFlightDiagnostic()> emitError) const {
  // TODO: update this method once `ptr.atomic_cmpxchg` is implemented.
  assert(false && "unimplemented, see TODO in the source.");
  return false;
}

bool AddressSpaceAttr::isValidAddrSpaceCast(
    Type tgt, Type src, function_ref<InFlightDiagnostic()> emitError) const {
  // TODO: update this method once the `ptr.addrspace_cast` op is added to the
  // dialect.
  assert(false && "unimplemented, see TODO in the source.");
  return false;
}

bool AddressSpaceAttr::isValidPtrIntCast(
    Type intLikeTy, Type ptrLikeTy,
    function_ref<InFlightDiagnostic()> emitError) const {
  // TODO: update this method once the int-cast ops are added to the `ptr`
  // dialect.
  assert(false && "unimplemented, see TODO in the source.");
  return false;
}

//===----------------------------------------------------------------------===//
// FunctionMetadataAttr
//===----------------------------------------------------------------------===//

static constexpr unsigned kReservedFunctionMetadataKinds[] = {
    llvm::LLVMContext::MD_dbg, llvm::LLVMContext::MD_prof};

static StringRef getFixedMetadataKindName(unsigned kind) {
  switch (kind) {
#define LLVM_FIXED_MD_KIND(EnumID, Name, Value)                                \
  case llvm::LLVMContext::EnumID:                                              \
    return Name;
#include "llvm/IR/FixedMetadataKinds.def"
#undef LLVM_FIXED_MD_KIND
  }
  llvm_unreachable("unknown fixed metadata kind");
}

LogicalResult
FunctionMetadataAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                             StringAttr metadataName, MDNodeAttr node) {
  (void)node;
  StringRef name = metadataName.getValue();
  if (name.empty())
    return emitError() << "function_metadata entry name must not be empty";
  if (llvm::any_of(kReservedFunctionMetadataKinds, [&](unsigned kind) {
        return name == getFixedMetadataKindName(kind);
      })) {
    return emitError() << "reserved function_metadata entry '" << name
                       << "' is not supported by the generic carrier";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// AliasScopeAttr
//===----------------------------------------------------------------------===//

LogicalResult
AliasScopeAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       Attribute id, AliasScopeDomainAttr domain,
                       StringAttr description) {
  (void)domain;
  (void)description;
  if (!llvm::isa<StringAttr, DistinctAttr>(id))
    return emitError()
           << "id of an alias scope must be a StringAttr or a DistrinctAttr";

  return success();
}

//===----------------------------------------------------------------------===//
// DINodeAttr
//===----------------------------------------------------------------------===//

bool DINodeAttr::classof(Attribute attr) {
  return llvm::isa<DIBasicTypeAttr, DICommonBlockAttr, DICompileUnitAttr,
                   DICompositeTypeAttr, DIDerivedTypeAttr, DIEnumeratorAttr,
                   DIFileAttr, DIGenericSubrangeAttr, DIGlobalVariableAttr,
                   DIImportedEntityAttr, DILabelAttr, DILexicalBlockAttr,
                   DILexicalBlockFileAttr, DILocalVariableAttr, DIModuleAttr,
                   DINamespaceAttr, DINullTypeAttr, DIAnnotationAttr,
                   DIStringTypeAttr, DISubprogramAttr, DISubrangeAttr,
                   DISubroutineTypeAttr>(attr);
}

//===----------------------------------------------------------------------===//
// DIScopeAttr
//===----------------------------------------------------------------------===//

bool DIScopeAttr::classof(Attribute attr) {
  return llvm::isa<DICommonBlockAttr, DICompileUnitAttr, DICompositeTypeAttr,
                   DIDerivedTypeAttr, DIFileAttr, DILocalScopeAttr,
                   DIModuleAttr, DINamespaceAttr>(attr);
}

//===----------------------------------------------------------------------===//
// DILocalScopeAttr
//===----------------------------------------------------------------------===//

bool DILocalScopeAttr::classof(Attribute attr) {
  return llvm::isa<DILexicalBlockAttr, DILexicalBlockFileAttr,
                   DISubprogramAttr>(attr);
}

//===----------------------------------------------------------------------===//
// DIVariableAttr
//===----------------------------------------------------------------------===//

bool DIVariableAttr::classof(Attribute attr) {
  return llvm::isa<DILocalVariableAttr, DIGlobalVariableAttr>(attr);
}

//===----------------------------------------------------------------------===//
// DITypeAttr
//===----------------------------------------------------------------------===//

bool DITypeAttr::classof(Attribute attr) {
  return llvm::isa<DINullTypeAttr, DIBasicTypeAttr, DICompositeTypeAttr,
                   DIDerivedTypeAttr, DIStringTypeAttr, DISubroutineTypeAttr>(
      attr);
}

//===----------------------------------------------------------------------===//
// DIDerivedTypeAttr
//===----------------------------------------------------------------------===//

LogicalResult DIDerivedTypeAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, unsigned tag, StringAttr name,
    DIFileAttr file, uint32_t line, DIScopeAttr scope, DITypeAttr baseType,
    uint64_t sizeInBits, uint32_t alignInBits, uint64_t offsetInBits,
    std::optional<unsigned> dwarfAddressSpace, DIFlags flags,
    Attribute extraData) {
  if (extraData && !llvm::isa<DINodeAttr, IntegerAttr>(extraData))
    return emitError() << "extraData must be a DINodeAttr or an IntegerAttr";
  return success();
}

//===----------------------------------------------------------------------===//
// TBAANodeAttr
//===----------------------------------------------------------------------===//

bool TBAANodeAttr::classof(Attribute attr) {
  return llvm::isa<TBAATypeDescriptorAttr, TBAARootAttr>(attr);
}

//===----------------------------------------------------------------------===//
// MemProfMIBAttr
//===----------------------------------------------------------------------===//

LogicalResult
MemProfMIBAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       DenseI64ArrayAttr callStack, StringAttr,
                       ArrayRef<MemProfContextSizeAttr>) {
  // The call stack feeds `Verifier::visitCallStackMetadata`, which needs at
  // least one frame hash. The other parameters are typed, so an empty stack
  // is the only bad shape that can get here.
  if (callStack.empty())
    return emitError() << "call stack of a memprof MemInfoBlock must not be "
                          "empty";
  return success();
}

//===----------------------------------------------------------------------===//
// MemoryEffectsAttr
//===----------------------------------------------------------------------===//

MemoryEffectsAttr MemoryEffectsAttr::get(MLIRContext *context,
                                         ArrayRef<ModRefInfo> memInfoArgs) {
  if (memInfoArgs.empty())
    return MemoryEffectsAttr::get(context, /*other=*/ModRefInfo::ModRef,
                                  /*argMem=*/ModRefInfo::ModRef,
                                  /*inaccessibleMem=*/ModRefInfo::ModRef,
                                  /*errnoMem=*/ModRefInfo::ModRef,
                                  /*targetMem0=*/ModRefInfo::ModRef,
                                  /*targetMem1=*/ModRefInfo::ModRef);
  if (memInfoArgs.size() == 6)
    return MemoryEffectsAttr::get(context, memInfoArgs[0], memInfoArgs[1],
                                  memInfoArgs[2], memInfoArgs[3],
                                  memInfoArgs[4], memInfoArgs[5]);
  return {};
}

bool MemoryEffectsAttr::isReadWrite() {
  if (this->getArgMem() != ModRefInfo::ModRef)
    return false;
  if (this->getInaccessibleMem() != ModRefInfo::ModRef)
    return false;
  if (this->getOther() != ModRefInfo::ModRef)
    return false;
  if (this->getErrnoMem() != ModRefInfo::ModRef)
    return false;
  if (this->getTargetMem0() != ModRefInfo::ModRef)
    return false;
  if (this->getTargetMem1() != ModRefInfo::ModRef)
    return false;
  return true;
}

//===----------------------------------------------------------------------===//
// CapturesAttr
//===----------------------------------------------------------------------===//

Attribute CapturesAttr::parse(AsmParser &parser, Type odsType) {
  using llvm::CaptureComponents;
  CaptureComponents other = CaptureComponents::None;
  std::optional<CaptureComponents> ret;
  CaptureComponents *current = &other;
  bool seenComponent = false;
  if (parser.parseLess())
    return {};
  do {
    if (succeeded(parser.parseOptionalKeyword("ret"))) {
      if (ret) {
        parser.emitError(parser.getCurrentLocation(),
                         "duplicate 'ret' location");
        return {};
      }
      if (parser.parseColon())
        return {};
      ret = CaptureComponents::None;
      current = &*ret;
      seenComponent = false;
    }
    llvm::SMLoc loc = parser.getCurrentLocation();
    StringRef keyword;
    if (parser.parseKeyword(&keyword))
      return {};
    std::optional<CaptureComponents> component =
        llvm::StringSwitch<std::optional<CaptureComponents>>(keyword)
            .Case("none", CaptureComponents::None)
            .Case("address_is_null", CaptureComponents::AddressIsNull)
            .Case("address", CaptureComponents::Address)
            .Case("read_provenance", CaptureComponents::ReadProvenance)
            .Case("provenance", CaptureComponents::Provenance)
            .Default(std::nullopt);
    if (!component) {
      parser.emitError(loc, "expected one of 'none', 'address', "
                            "'address_is_null', 'provenance' or "
                            "'read_provenance'");
      return {};
    }
    if (seenComponent && (llvm::capturesNothing(*component) ||
                          llvm::capturesNothing(*current))) {
      parser.emitError(loc, "cannot use 'none' with other component");
      return {};
    }
    *current |= *component;
    seenComponent = true;
  } while (succeeded(parser.parseOptionalComma()));
  if (parser.parseGreater())
    return {};
  return CapturesAttr::get(parser.getContext(), other, ret.value_or(other));
}

void CapturesAttr::print(AsmPrinter &printer) const {
  llvm::CaptureComponents other = getOther();
  llvm::CaptureComponents ret = getRet();
  llvm::raw_ostream &os = printer.getStream();
  llvm::ListSeparator ls;
  os << '<';
  if (!llvm::capturesNothing(other) || other == ret)
    os << ls << other;
  if (other != ret)
    os << ls << "ret: " << ret;
  os << '>';
}

//===----------------------------------------------------------------------===//
// DIExpression
//===----------------------------------------------------------------------===//

DIExpressionAttr DIExpressionAttr::get(MLIRContext *context) {
  return get(context, ArrayRef<DIExpressionElemAttr>({}));
}

ParseResult parseExpressionArg(AsmParser &parser, uint64_t opcode,
                               SmallVector<uint64_t> &args) {
  auto operandParser = [&]() -> LogicalResult {
    uint64_t operand = 0;
    if (!args.empty() && opcode == llvm::dwarf::DW_OP_LLVM_convert) {
      // Attempt to parse a keyword.
      StringRef keyword;
      if (succeeded(parser.parseOptionalKeyword(&keyword))) {
        operand = llvm::dwarf::getAttributeEncoding(keyword);
        if (operand == 0) {
          // The keyword is invalid.
          return parser.emitError(parser.getCurrentLocation())
                 << "encountered unknown attribute encoding \"" << keyword
                 << "\"";
        }
      }
    }

    // operand should be non-zero if a keyword was parsed. Otherwise, the
    // operand MUST be an integer.
    if (operand == 0) {
      // Parse the next operand as an integer.
      if (parser.parseInteger(operand)) {
        return parser.emitError(parser.getCurrentLocation())
               << "expected integer operand";
      }
    }

    args.push_back(operand);
    return success();
  };

  // Parse operands as a comma-separated list.
  return parser.parseCommaSeparatedList(operandParser);
}

void printExpressionArg(AsmPrinter &printer, uint64_t opcode,
                        ArrayRef<uint64_t> args) {
  size_t i = 0;
  llvm::interleaveComma(args, printer, [&](uint64_t operand) {
    if (i > 0 && opcode == llvm::dwarf::DW_OP_LLVM_convert) {
      if (const StringRef keyword =
              llvm::dwarf::AttributeEncodingString(operand);
          !keyword.empty()) {
        printer << keyword;
        return;
      }
    }
    // All operands are expected to be printed as integers.
    printer << operand;
    i++;
  });
}

//===----------------------------------------------------------------------===//
// DICompositeTypeAttr
//===----------------------------------------------------------------------===//

DIRecursiveTypeAttrInterface
DICompositeTypeAttr::withRecId(DistinctAttr recId) {
  return DICompositeTypeAttr::get(
      getContext(), recId, getIsRecSelf(), getTag(), getName(), getFile(),
      getLine(), getScope(), getBaseType(), getFlags(), getSizeInBits(),
      getAlignInBits(), getDataLocation(), getRank(), getAllocated(),
      getAssociated(), getIdentifier(), getDiscriminator(), getElements());
}

DIRecursiveTypeAttrInterface
DICompositeTypeAttr::getRecSelf(DistinctAttr recId) {
  return DICompositeTypeAttr::get(recId.getContext(), recId, /*isRecSelf=*/true,
                                  0, {}, {}, 0, {}, {}, DIFlags(), 0, 0, {}, {},
                                  {}, {}, {}, {}, {});
}

//===----------------------------------------------------------------------===//
// DISourceLanguageNameAttr
//===----------------------------------------------------------------------===//

static ParseResult parseSourceLanguage(AsmParser &parser,
                                       DISourceLanguageNameAttr &language) {
  DISourceLanguageNameAttr nestedLanguage;
  OptionalParseResult nestedResult =
      parser.parseOptionalAttribute(nestedLanguage);
  if (nestedResult.has_value()) {
    if (failed(*nestedResult))
      return failure();
    language = nestedLanguage;
    return success();
  }

  // If we cannot parse the full attr, try to just parse a DWARF language.
  SMLoc loc = parser.getCurrentLocation();
  StringRef spelling;
  if (parser.parseKeyword(&spelling))
    return failure();
  if (unsigned value = llvm::dwarf::getLanguage(spelling)) {
    language = DISourceLanguageNameAttr::get(
        parser.getContext(), value, /*name=*/0, /*version=*/std::nullopt,
        /*dialect=*/0);
    return success();
  }
  return parser.emitError(loc)
         << "invalid debug info source language: " << spelling;
}

static void printSourceLanguage(AsmPrinter &printer,
                                DISourceLanguageNameAttr language) {
  // Print only the DWARF language if the other fields are not set.
  if (language.getLanguage() && !language.getName() && !language.getVersion() &&
      !language.getDialect()) {
    printer << llvm::dwarf::LanguageString(language.getLanguage());
    return;
  }
  printer.printAttribute(language);
}

LogicalResult DISourceLanguageNameAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, unsigned language,
    unsigned name, std::optional<uint32_t> version, unsigned /*dialect*/) {
  if (static_cast<bool>(language) == static_cast<bool>(name))
    return emitError() << "expected exactly one of language or name";
  if (name && !version)
    return emitError() << "DW_LNAME requires a version";
  if (language && version)
    return emitError() << "DW_LANG cannot have a version";
  return success();
}

//===----------------------------------------------------------------------===//
// DICompileUnitAttr
//===----------------------------------------------------------------------===//

DIRecursiveTypeAttrInterface DICompileUnitAttr::withRecId(DistinctAttr recId) {
  return DICompileUnitAttr::get(
      getContext(), recId, getIsRecSelf(), getId(), getSourceLanguage(),
      getFile(), getProducer(), getIsOptimized(), getEmissionKind(),
      getIsDebugInfoForProfiling(), getNameTableKind(), getSplitDebugFilename(),
      getImportedEntities());
}

DIRecursiveTypeAttrInterface DICompileUnitAttr::getRecSelf(DistinctAttr recId) {

  return DICompileUnitAttr::get(
      recId.getContext(), recId, /*isRecSelf=*/true, /*id=*/{},
      /*sourceLanguage=*/{},
      /*file=*/{}, /*producer=*/{}, /*isOptimized=*/false, DIEmissionKind::None,
      /*isDebugInfoForProfiling=*/false, DINameTableKind::Default,
      /*splitDebugFilename=*/{}, /*importedEntities=*/{});
}

LogicalResult DICompileUnitAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, DistinctAttr recId,
    bool isRecSelf, DistinctAttr id, DISourceLanguageNameAttr sourceLanguage,
    DIFileAttr file, StringAttr producer, bool isOptimized,
    DIEmissionKind emissionKind, bool isDebugInfoForProfiling,
    DINameTableKind nameTableKind, StringAttr splitDebugFilename,
    ArrayRef<DINodeAttr> importedEntities) {
  if (isRecSelf)
    return success();
  if (!sourceLanguage)
    return emitError() << "sourceLanguage must be set";
  return success();
}

//===----------------------------------------------------------------------===//
// DISubprogramAttr
//===----------------------------------------------------------------------===//

DIRecursiveTypeAttrInterface DISubprogramAttr::withRecId(DistinctAttr recId) {
  return DISubprogramAttr::get(getContext(), recId, getIsRecSelf(), getId(),
                               getCompileUnit(), getScope(), getName(),
                               getLinkageName(), getFile(), getLine(),
                               getScopeLine(), getSubprogramFlags(), getType(),
                               getRetainedNodes(), getAnnotations());
}

DIRecursiveTypeAttrInterface DISubprogramAttr::getRecSelf(DistinctAttr recId) {
  return DISubprogramAttr::get(recId.getContext(), recId, /*isRecSelf=*/true,
                               {}, {}, {}, {}, {}, {}, 0, 0, {}, {}, {}, {});
}

//===----------------------------------------------------------------------===//
// ConstantRangeAttr
//===----------------------------------------------------------------------===//

Attribute ConstantRangeAttr::parse(AsmParser &parser, Type odsType) {
  llvm::SMLoc loc = parser.getCurrentLocation();
  IntegerType widthType;
  if (parser.parseLess() || parser.parseType(widthType) ||
      parser.parseComma()) {
    return Attribute{};
  }
  unsigned bitWidth = widthType.getWidth();
  APInt lower(bitWidth, 0);
  APInt upper(bitWidth, 0);
  if (parser.parseInteger(lower) || parser.parseComma() ||
      parser.parseInteger(upper) || parser.parseGreater())
    return Attribute{};
  // Non-positive numbers may use more bits than `bitWidth`
  lower = lower.sextOrTrunc(bitWidth);
  upper = upper.sextOrTrunc(bitWidth);
  return parser.getChecked<ConstantRangeAttr>(loc, parser.getContext(), lower,
                                              upper);
}

void ConstantRangeAttr::print(AsmPrinter &printer) const {
  printer << "<i" << getLower().getBitWidth() << ", " << getLower() << ", "
          << getUpper() << ">";
}

LogicalResult
ConstantRangeAttr::verify(llvm::function_ref<InFlightDiagnostic()> emitError,
                          APInt lower, APInt upper) {
  if (lower.getBitWidth() != upper.getBitWidth())
    return emitError()
           << "expected lower and upper to have matching bitwidths but got "
           << lower.getBitWidth() << " vs. " << upper.getBitWidth();
  return success();
}

//===----------------------------------------------------------------------===//
// TargetFeaturesAttr
//===----------------------------------------------------------------------===//

TargetFeaturesAttr TargetFeaturesAttr::get(MLIRContext *context,
                                           llvm::ArrayRef<StringRef> features) {
  return Base::get(context,
                   llvm::map_to_vector(features, [&](StringRef feature) {
                     return StringAttr::get(context, feature);
                   }));
}

TargetFeaturesAttr
TargetFeaturesAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                               MLIRContext *context,
                               llvm::ArrayRef<StringRef> features) {
  return Base::getChecked(emitError, context,
                          llvm::map_to_vector(features, [&](StringRef feature) {
                            return StringAttr::get(context, feature);
                          }));
}

TargetFeaturesAttr TargetFeaturesAttr::get(MLIRContext *context,
                                           StringRef targetFeatures) {
  SmallVector<StringRef> features;
  targetFeatures.split(features, ',', /*MaxSplit=*/-1,
                       /*KeepEmpty=*/false);
  return get(context, features);
}

TargetFeaturesAttr
TargetFeaturesAttr::getChecked(function_ref<InFlightDiagnostic()> emitError,
                               MLIRContext *context, StringRef targetFeatures) {
  SmallVector<StringRef> features;
  targetFeatures.split(features, ',', /*MaxSplit=*/-1,
                       /*KeepEmpty=*/false);
  ArrayRef featuresRef(features);
  return getChecked(emitError, context, featuresRef);
}

LogicalResult
TargetFeaturesAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                           llvm::ArrayRef<StringAttr> features) {
  for (StringAttr featureAttr : features) {
    if (!featureAttr || featureAttr.empty())
      return emitError() << "target features can not be null or empty";
    auto feature = featureAttr.strref();
    if (feature[0] != '+' && feature[0] != '-')
      return emitError() << "target features must start with '+' or '-'";
    if (feature.contains(','))
      return emitError() << "target features can not contain ','";
  }
  return success();
}

bool TargetFeaturesAttr::contains(StringAttr feature) const {
  if (nullOrEmpty())
    return false;
  // Note: Using StringAttr does pointer comparisons.
  return llvm::is_contained(getFeatures(), feature);
}

bool TargetFeaturesAttr::contains(StringRef feature) const {
  if (nullOrEmpty())
    return false;
  return llvm::is_contained(getFeatures(), feature);
}

std::string TargetFeaturesAttr::getFeaturesString() const {
  std::string featuresString;
  llvm::raw_string_ostream ss(featuresString);
  llvm::interleave(
      getFeatures(), ss, [&](auto &feature) { ss << feature.strref(); }, ",");
  return featuresString;
}

TargetFeaturesAttr TargetFeaturesAttr::featuresAt(Operation *op) {
  auto parentFunction = op->getParentOfType<FunctionOpInterface>();
  if (!parentFunction)
    return {};
  Operation *parentOp = parentFunction.getOperation();
  if (auto llvmFunc = dyn_cast<LLVMFuncOp>(parentOp))
    return llvmFunc.getTargetFeaturesAttr();

  // Dynamic operation definitions do not support direct inherent attribute
  // lookup. Use the safe walker for other FunctionOpInterface implementations.
  TargetFeaturesAttr targetFeatures;
  parentOp->getName().walkInherentAttrs(
      parentOp, [&](StringRef name, Attribute &attr) {
        if (name == getAttributeName())
          targetFeatures = dyn_cast<TargetFeaturesAttr>(attr);
      });
  if (targetFeatures)
    return targetFeatures;
  return parentOp->getDiscardableAttrOfType<TargetFeaturesAttr>(
      getAttributeName());
}

FailureOr<Attribute> TargetFeaturesAttr::query(DataLayoutEntryKey key) {
  auto stringKey = dyn_cast<StringAttr>(key);
  if (!stringKey)
    return failure();

  if (contains(stringKey))
    return UnitAttr::get(getContext());

  if (contains((std::string("+") + stringKey.strref()).str()))
    return BoolAttr::get(getContext(), true);

  if (contains((std::string("-") + stringKey.strref()).str()))
    return BoolAttr::get(getContext(), false);

  return failure();
}

//===----------------------------------------------------------------------===//
// TargetAttr
//===----------------------------------------------------------------------===//

FailureOr<::mlir::Attribute> TargetAttr::query(DataLayoutEntryKey key) {
  if (auto stringAttrKey = dyn_cast<StringAttr>(key)) {
    if (stringAttrKey.getValue() == "triple")
      return getTriple();
    if (stringAttrKey.getValue() == "chip")
      return getChip();
    if (stringAttrKey.getValue() == "features" && getFeatures())
      return getFeatures();
  }
  return failure();
}

//===----------------------------------------------------------------------===//
// ModuleFlagAttr
//===----------------------------------------------------------------------===//

LogicalResult LLVM::detail::verifyModuleFlagValue(
    StringAttr key, Attribute value,
    function_ref<InFlightDiagnostic()> emitError) {
  if (key == LLVMDialect::getModuleFlagKeyCGProfileName()) {
    auto arrayAttr = dyn_cast<ArrayAttr>(value);
    if ((!arrayAttr) || (!llvm::all_of(arrayAttr, [](Attribute attr) {
          return isa<ModuleFlagCGProfileEntryAttr>(attr);
        })))
      return emitError()
             << "'CG Profile' key expects an array of '#llvm.cgprofile_entry'";
    return success();
  }

  if (key == LLVMDialect::getModuleFlagKeyProfileSummaryName()) {
    if (!isa<ModuleFlagProfileSummaryAttr>(value))
      return emitError() << "'ProfileSummary' key expects a "
                            "'#llvm.profile_summary' attribute";
    return success();
  }

  if (auto intAttr = dyn_cast<IntegerAttr>(value)) {
    if (!isa<IntegerType>(intAttr.getType()))
      return emitError() << "integer module flag value for key '" << key
                         << "' must have an integer type";
    return success();
  }

  if (isa<StringAttr, IntrinsicIntegerAttrInterface>(value))
    return success();

  // Allow non-empty ArrayAttr of StringAttrs to represent MDTuples of
  // MDStrings (e.g. the "riscv-isa" module flag). Integer values within
  // MDTuples are not handled here because integer module flags are encoded as
  // ConstantAsMetadata at the top level (not as MDTuples), so no known use
  // case requires an array-of-integers representation.
  if (auto arrayAttr = dyn_cast<ArrayAttr>(value))
    if (!arrayAttr.empty() &&
        llvm::all_of(arrayAttr, [](Attribute a) { return isa<StringAttr>(a); }))
      return success();

  return emitError()
         << "only integer, integer-like dialect attributes, string, "
            "and string-array values are currently supported for "
            "unknown key '"
         << key << "'";
}

LogicalResult
ModuleFlagAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                       LLVM::ModFlagBehavior flagBehavior, StringAttr key,
                       Attribute value) {
  return LLVM::detail::verifyModuleFlagValue(key, value, emitError);
}

static ParseResult parseModuleFlagValue(AsmParser &parser, Attribute &value) {
  SMLoc loc = parser.getCurrentLocation();
  Builder &builder = parser.getBuilder();
  APInt intValue;
  IntegerType type;
  if (succeeded(parser.parseOptionalKeyword("true"))) {
    intValue = APInt(/*numBits=*/2, 1);
    type = builder.getI1Type();
  } else if (succeeded(parser.parseOptionalKeyword("false"))) {
    intValue = APInt(/*numBits=*/2, 0);
    type = builder.getI1Type();
  } else {
    OptionalParseResult intResult = parser.parseOptionalInteger(intValue);
    if (!intResult.has_value())
      return parser.parseAttribute(value);
    if (failed(*intResult))
      return failure();
    // Most LLVM module flags hold i32 values, so untyped literals are i32.
    type = builder.getI32Type();
  }

  if (succeeded(parser.parseOptionalColon())) {
    SMLoc typeLoc = parser.getCurrentLocation();
    if (parser.parseType(type))
      return failure();
    if (!type.isSignless())
      return parser.emitError(typeLoc)
             << "expected a signless integer type, got " << type;
  }

  unsigned width = type.getWidth();
  if (intValue.isNegative() ? intValue.getSignificantBits() > width
                            : intValue.getActiveBits() > width)
    return parser.emitError(loc) << "integer value too large for " << type;
  value = IntegerAttr::get(type, intValue.sextOrTrunc(width));
  return success();
}

static void printModuleFlagValue(AsmPrinter &printer, Attribute value) {
  // The generic printer elides i64, which would then parse back as i32.
  if (auto intAttr = dyn_cast<IntegerAttr>(value)) {
    printer.printAttributeWithoutType(intAttr);
    printer << " : " << intAttr.getType();
    return;
  }
  printer.printAttribute(value);
}

ModFlagBehavior ModuleFlagAttr::getModuleFlagBehavior() const {
  return getBehavior();
}

StringAttr ModuleFlagAttr::getModuleFlagKey() const { return getKey(); }

Attribute ModuleFlagAttr::getModuleFlagValue() const { return getValue(); }

//===----------------------------------------------------------------------===//
// MDAddrSpaceCastAttr
//===----------------------------------------------------------------------===//

LogicalResult
MDAddrSpaceCastAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                            Attribute arg, unsigned addressSpace) {
  // `addrspacecast` operates on pointers, so the operand must be a metadata
  // attribute that models a pointer-typed constant.
  if (!isa<MDGlobalValueAttr, MDNullAttr, MDAddrSpaceCastAttr>(arg))
    return emitError() << "expected #llvm.md_global_value, #llvm.md_null, or "
                          "#llvm.md_addrspacecast operand, but got "
                       << arg;
  return success();
}

//===----------------------------------------------------------------------===//
// DIEnumeratorAttr
//===----------------------------------------------------------------------===//

LogicalResult
DIEnumeratorAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                         StringAttr name, IntegerAttr value, bool isUnsigned) {
  if (!value.getType().isSignlessInteger())
    return emitError() << "expected signless integer type for 'value'";
  return success();
}
