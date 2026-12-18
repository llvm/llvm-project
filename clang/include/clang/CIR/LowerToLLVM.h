//====- LowerToLLVM.h- Lowering from CIR to LLVM --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares an interface for converting CIR modules to LLVM IR.
//
//===----------------------------------------------------------------------===//
#ifndef CLANG_CIR_LOWERTOLLVM_H
#define CLANG_CIR_LOWERTOLLVM_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "clang/CIR/LoweringHelpers.h"
#include "clang/CIR/MissingFeatures.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/VirtualFileSystemFwd.h"
#include <memory>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
} // namespace mlir

namespace cir {

namespace direct {

struct LLVMBlockAddressInfo {
  // Get the next tag index
  uint32_t getTagIndex() { return blockTagOpIndex++; }

  void mapBlockTag(cir::BlockAddrInfoAttr info, mlir::LLVM::BlockTagOp tagOp) {
    [[maybe_unused]] auto result = blockInfoToTagOp.try_emplace(info, tagOp);
    assert(result.second &&
           "attempting to map a BlockTag operation that is already mapped");
  }

  // Lookup a BlockTagOp, may return nullptr if not yet registered.
  mlir::LLVM::BlockTagOp lookupBlockTag(cir::BlockAddrInfoAttr info) const {
    return blockInfoToTagOp.lookup(info);
  }

  // Record an unresolved BlockAddressOp that needs patching later.
  void addUnresolvedBlockAddress(mlir::LLVM::BlockAddressOp op,
                                 cir::BlockAddrInfoAttr info) {
    unresolvedBlockAddressOp.try_emplace(op, info);
  }

  void clearUnresolvedMap() { unresolvedBlockAddressOp.clear(); }

  llvm::DenseMap<mlir::LLVM::BlockAddressOp, cir::BlockAddrInfoAttr> &
  getUnresolvedBlockAddress() {
    return unresolvedBlockAddressOp;
  }

private:
  // Maps a (function name, label name) pair to the corresponding BlockTagOp.
  // Used to resolve CIR LabelOps into their LLVM BlockTagOp.
  llvm::DenseMap<cir::BlockAddrInfoAttr, mlir::LLVM::BlockTagOp>
      blockInfoToTagOp;
  // Tracks BlockAddressOps that could not yet be fully resolved because
  // their BlockTagOp was not available at the time of lowering. The map
  // stores the unresolved BlockAddressOp along with its (function name, label
  // name) pair so it can be patched later.
  llvm::DenseMap<mlir::LLVM::BlockAddressOp, cir::BlockAddrInfoAttr>
      unresolvedBlockAddressOp;
  int32_t blockTagOpIndex = 0;
};

/// Lowers CIR TBAA attributes to the LLVM dialect, caching the lowered type
/// descriptors for the whole module.
struct LLVMTBAALowering {
  explicit LLVMTBAALowering(mlir::ModuleOp module) {
    mlir::MLIRContext *ctx = module.getContext();
    auto lang = module->getAttrOfType<cir::SourceLanguageAttr>(
        cir::CIRDialect::getSourceLanguageAttrName());
    bool isCXX = lang && (lang.isCXX() || lang.isOpenCLCXX());
    auto root = mlir::LLVM::TBAARootAttr::get(
        ctx, mlir::StringAttr::get(ctx, isCXX ? "Simple C++ TBAA"
                                              : "Simple C/C++ TBAA"));
    cache[cir::TBAAOmnipotentCharAttr::get(ctx)] =
        createScalarTypeNode("omnipotent char", root);
    cache[cir::TBAAVTablePointerAttr::get(ctx)] =
        createScalarTypeNode("vtable pointer", root);
  }

  /// Returns the LLVM access tags for \p tag, or null if there is no tag.
  mlir::ArrayAttr lowerTag(cir::TBAATagAttr tag) {
    if (!tag)
      return {};
    return mlir::ArrayAttr::get(tag.getContext(), lowerTagAttr(tag));
  }

  /// Returns the LLVM tbaa.struct fields for \p fields, or null if there are
  /// none.
  mlir::ArrayAttr lowerStructFields(mlir::ArrayAttr fields) {
    if (!fields)
      return {};
    llvm::SmallVector<mlir::Attribute> lowered;
    for (auto field : fields.getAsRange<cir::TBAAStructFieldAttr>())
      lowered.push_back(mlir::LLVM::TBAAStructFieldAttr::get(
          field.getContext(), field.getOffset(), field.getSize(),
          lowerTagAttr(field.getTag())));
    return mlir::ArrayAttr::get(fields.getContext(), lowered);
  }

  /// Returns the LLVM access tag for \p tag.
  mlir::LLVM::TBAATagAttr lowerTagAttr(cir::TBAATagAttr tag) {
    return mlir::LLVM::TBAATagAttr::get(lowerTypeDescriptor(tag.getBase()),
                                        lowerTypeDescriptor(tag.getAccess()),
                                        tag.getOffset());
  }

private:
  mlir::LLVM::TBAATypeDescriptorAttr
  createScalarTypeNode(llvm::StringRef name, mlir::LLVM::TBAANodeAttr parent) {
    return mlir::LLVM::TBAATypeDescriptorAttr::get(
        parent.getContext(), name,
        mlir::LLVM::TBAAMemberAttr::get(parent, /*offset=*/0));
  }

  mlir::LLVM::TBAATypeDescriptorAttr
  lowerTypeDescriptor(cir::TBAATypeDescriptorAttr typeDesc) {
    if (mlir::LLVM::TBAATypeDescriptorAttr cached = cache.lookup(typeDesc))
      return cached;

    mlir::LLVM::TBAATypeDescriptorAttr lowered =
        llvm::TypeSwitch<cir::TBAATypeDescriptorAttr,
                         mlir::LLVM::TBAATypeDescriptorAttr>(typeDesc)
            .Case([&](cir::TBAAScalarAttr scalar) {
              cir::TBAATypeDescriptorAttr parent = scalar.getParent();
              if (!parent)
                parent = cir::TBAAOmnipotentCharAttr::get(scalar.getContext());
              return createScalarTypeNode(scalar.getId(),
                                          lowerTypeDescriptor(parent));
            })
            .Case([&](cir::TBAAStructAttr record) {
              llvm::SmallVector<mlir::LLVM::TBAAMemberAttr> members;
              for (cir::TBAAMemberAttr member : record.getMembers())
                members.push_back(mlir::LLVM::TBAAMemberAttr::get(
                    lowerTypeDescriptor(member.getTypeDesc()),
                    member.getOffset()));
              return mlir::LLVM::TBAATypeDescriptorAttr::get(
                  record.getContext(), record.getId(), members);
            });
    return cache[typeDesc] = lowered;
  }

  llvm::DenseMap<cir::TBAATypeDescriptorAttr,
                 mlir::LLVM::TBAATypeDescriptorAttr>
      cache;
};

/// Annotation strings and arguments, shared by all annotations in a module.
struct LLVMAnnotationGlobals {
  explicit LLVMAnnotationGlobals(mlir::ModuleOp module) {
    assert(!cir::MissingFeatures::annotationConstantAddrSpace());
    auto asAttr = mlir::dyn_cast_if_present<mlir::IntegerAttr>(
        mlir::DataLayout(module).getGlobalMemorySpace());
    addrSpace = asAttr ? asAttr.getUInt() : 0;
  }

  unsigned addrSpace;
  llvm::StringMap<mlir::LLVM::GlobalOp> stringCache;
  llvm::StringMap<mlir::LLVM::GlobalOp> argStringCache;
  llvm::MapVector<mlir::ArrayAttr, mlir::LLVM::GlobalOp> argsCache;
};

/// The state that the conversion shares between the steps before it, the
/// patterns and the steps after it.
struct CIRToLLVMConversionState {
  explicit CIRToLLVMConversionState(mlir::ModuleOp module);

  mlir::ModuleOp module;

  // CIR type of each symbol before lowering, for lookups that find the
  // already-lowered LLVM symbol after replacement. This must cover every
  // symbol kind that can be replaced: a kind missing from this loop
  // quietly falls back to the adjusted LLVM type in readers (here and in
  // LoweringHelpers).
  // Aliases are covered: they are GlobalOp and FuncOp ops with an
  // aliasee, not separate symbol kinds.
  CIRPreConversionTypeMap preConversionTypes;
  mlir::DataLayout dl;
  /// Tracks the state required to lower CIR `LabelOp` and `BlockAddressOp`.
  /// Maps labels to their corresponding `BlockTagOp` and keeps bookkeeping
  /// of unresolved `BlockAddressOp`s until they are matched with the
  /// corresponding `BlockTagOp` in `resolveBlockAddressOp`.
  LLVMBlockAddressInfo blockInfoAddr;
  /// Cached symbol table collection used by call lowering patterns to avoid
  /// repeated O(M) module-wide symbol scans for every call site.
  mlir::SymbolTableCollection symbolTables;
  LLVMAnnotationGlobals annotationGlobals;
  LLVMTBAALowering tbaaLowering;

  struct CollectedAnnotation {
    mlir::StringAttr symName;
    cir::AnnotationAttr annotation;
    mlir::Location loc;
    CollectedAnnotation(mlir::StringAttr symName,
                        cir::AnnotationAttr annotation, mlir::Location loc)
        : symName(symName), annotation(annotation), loc(loc) {}
  };
  llvm::SmallVector<CollectedAnnotation> collectedAnnotations;
};

/// Run the steps that need the CIR before it is converted: lowering of the
/// module attributes and collection of the annotations. Call it before the
/// conversion is applied.
void prepareCIRToLLVMConversion(CIRToLLVMConversionState &state);

/// Add the conversion of the CIR types to \p converter.
void populateCIRToLLVMTypeConversion(mlir::LLVMTypeConverter &converter,
                                     CIRToLLVMConversionState &state);

/// Add the patterns that convert CIR to LLVM.
void populateCIRToLLVMConversionPatterns(
    const mlir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns,
    CIRToLLVMConversionState &state);

/// Mark CIR, builtin and func illegal and LLVM legal.
void configureCIRToLLVMConversionLegality(
    mlir::ConversionTarget &target, const mlir::LLVMTypeConverter &converter);

/// The operations to pass to the conversion: the module and the unreachable
/// operations that it does not reach.
void getOpsToConvert(CIRToLLVMConversionState &state,
                     llvm::SmallVectorImpl<mlir::Operation *> &ops);

/// The configuration to apply the conversion with. The patterns require that
/// pattern rollback is off.
mlir::ConversionConfig getCIRToLLVMConversionConfig();

/// Run the steps that follow the conversion: global constructors and
/// destructors, annotations and block addresses. Call it after the conversion
/// succeeded.
void finalizeCIRToLLVMConversion(CIRToLLVMConversionState &state);

/// Lowers \p mlirModule, a CIR module, to an LLVM module in \p llvmCtx.
/// Returns null if lowering fails; the error has then been reported through
/// the MLIR diagnostic engine of \p mlirModule's context.
std::unique_ptr<llvm::Module> lowerDirectlyFromCIRToLLVMIR(
    mlir::ModuleOp mlirModule, llvm::LLVMContext &llvmCtx, bool enableOpenMP,
    llvm::StringRef mlirSaveTempsOutFile = {},
    llvm::vfs::FileSystem *fs = nullptr, bool enableOptimizations = false,
    bool disableVerification = false);
} // namespace direct
} // namespace cir

#endif // CLANG_CIR_LOWERTOLLVM_H
