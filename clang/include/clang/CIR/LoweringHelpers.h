//====- LoweringHelpers.h - Lowering helper functions ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares helper functions for lowering from CIR to LLVM or MLIR.
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_CLANG_CIR_LOWERINGHELPERS_H
#define LLVM_CLANG_CIR_LOWERINGHELPERS_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "llvm/ADT/DenseMap.h"

// CIR type of each symbol before lowering. Built once before conversion:
// lookups after a replacement find the LLVM symbol, whose type may have been
// adjusted during lowering (split rows, flexible array), and use this
// instead, so the answer does not depend on lowering order.
// Symbols absent from the map were never CIR and keep the converted-type
// view.
//
// Entries are keyed by the full symbol reference: a symbol in a nested symbol
// table (e.g. a gpu.module) may share its name with one in the enclosing
// module.
class CIRPreConversionTypeMap {
public:
  /// The type recorded for \p symbol, created null if there is none.
  mlir::Type &operator[](mlir::Operation *symbol);
  /// The type recorded for \p symbol, null if there is none.
  mlir::Type operator[](mlir::Operation *symbol) const;

private:
  // The full reference to \p symbol from the module being lowered, such as
  // @kernels::@g. A module-level symbol is the flat reference @g.
  static mlir::SymbolRefAttr getKey(mlir::Operation *symbol);
  llvm::DenseMap<mlir::SymbolRefAttr, mlir::Type> types;
};

mlir::DenseElementsAttr
convertStringAttrToDenseElementsAttr(cir::ConstArrayAttr attr, mlir::Type type);

/// Return a zero with the lowered element type's width or float semantics.
template <typename StorageTy> StorageTy getZeroInitFromType(mlir::Type ty);
template <> mlir::APInt getZeroInitFromType(mlir::Type ty);
template <> mlir::APFloat getZeroInitFromType(mlir::Type ty);

template <typename AttrTy, typename StorageTy>
std::optional<mlir::DenseElementsAttr>
convertToDenseElementsAttr(cir::ConstArrayAttr attr,
                           const llvm::SmallVectorImpl<int64_t> &dims,
                           mlir::Type convertedElementType);

std::optional<mlir::Attribute>
lowerConstArrayAttr(cir::ConstArrayAttr constArr,
                    mlir::SymbolTableCollection &symbolTables,
                    const mlir::TypeConverter *converter,
                    const CIRPreConversionTypeMap &preConversionTypes,
                    mlir::ModuleOp moduleOp, mlir::Operation *symbolScope);

std::optional<mlir::Attribute>
lowerConstRecordAttr(cir::ConstRecordAttr constRecord,
                     mlir::SymbolTableCollection &symbolTables,
                     const mlir::TypeConverter *converter,
                     const CIRPreConversionTypeMap &preConversionTypes,
                     mlir::ModuleOp moduleOp, mlir::Operation *symbolScope);

/// Return \p attr with the trailing zeros of any array that
/// adjustGlobalTypeForInit would split off written out as explicit zero
/// elements, so that it lowers to its own type. For constants that, unlike
/// global initializers, cannot change type.
mlir::Attribute spellOutSplitTrailingZeros(mlir::Attribute attr);

/// Adjust \p llvmType (the converted type of \p init) to the concrete LLVM type
/// a global constant initialized with \p init actually lowers to. This differs
/// from a plain type conversion for flexible-array-member and union
/// initializers, and the adjustment recurses through nested aggregates. Returns
/// \p llvmType unchanged when no adjustment is needed. This is the single
/// source of truth for the shape of a lowered record constant; the
/// value-producing paths (the insertvalue visitor and lowerConstRecordAttr)
/// conform to it. Returns null if the input type or an initializer type cannot
/// be lowered. If provided, \p failedType receives the CIR initializer type
/// whose conversion failed, including in nested aggregates.
mlir::Type adjustGlobalTypeForInit(mlir::Type llvmType, mlir::Attribute init,
                                   const mlir::TypeConverter &converter,
                                   const mlir::DataLayout &dataLayout,
                                   mlir::Type *failedType = nullptr);

// A version of adjustGlobalTypeForInit which records where additional padding
// was added in the middle, so we can properly adjust field indexes.
mlir::Type
adjustGlobalTypeForInit(mlir::Type llvmType, mlir::Attribute init,
                        const mlir::TypeConverter &converter,
                        const mlir::DataLayout &dataLayout,
                        llvm::SmallVectorImpl<unsigned> &paddingAddedIndexes,
                        mlir::Type *failedType = nullptr);

mlir::Value getConstAPInt(mlir::OpBuilder &bld, mlir::Location loc,
                          mlir::Type typ, const llvm::APInt &val);

mlir::Value getConst(mlir::OpBuilder &bld, mlir::Location loc, mlir::Type typ,
                     unsigned val);

mlir::Value createShL(mlir::OpBuilder &bld, mlir::Value lhs, unsigned rhs);

mlir::Value createAShR(mlir::OpBuilder &bld, mlir::Value lhs, unsigned rhs);

mlir::Value createAnd(mlir::OpBuilder &bld, mlir::Value lhs,
                      const llvm::APInt &rhs);

mlir::Value createLShR(mlir::OpBuilder &bld, mlir::Value lhs, unsigned rhs);

mlir::Type convertTypeForMemory(const mlir::TypeConverter &converter,
                                mlir::DataLayout const &dataLayout,
                                mlir::Type type, bool isForHLSL = false);

/// The type of a load/store's *value*, as opposed to convertTypeForMemory's
/// type of the memory it lives in. The two are effectively identical except
/// with split-storage bit-int.
mlir::Type convertTypeForLoadStore(const mlir::TypeConverter &converter,
                                   mlir::DataLayout const &dataLayout,
                                   mlir::Type type);

/// Lower a scalar CIR constant (#cir.int, #cir.fp or #cir.bool) to a builtin
/// attribute of type \p llvmType. Callers pass the value type (i1 for a bool)
/// or the memory type (i8 for a bool); a split-storage _BitInt has no scalar
/// memory form and goes through getBitIntStorageAttr instead. Returns null for
/// any other attribute.
mlir::TypedAttr lowerScalarConstAttr(mlir::Attribute attr, mlir::Type llvmType);

// Convert a bit-int value to its llvm value, which can be either an array, or
// just a large-power-of-2 integer.
mlir::Attribute getBitIntStorageAttr(mlir::ConversionPatternRewriter &rewriter,
                                     cir::IntAttr attr,
                                     const mlir::DataLayout &dataLayout);

bool hasBooleanRepresentation(mlir::Type type);

#endif
