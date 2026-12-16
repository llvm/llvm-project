//===- DataLayoutImporter.cpp - LLVM to MLIR data layout conversion -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Target/LLVMIR/DataLayoutImporter.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Target/LLVMIR/DataLayoutTranslator.h"
#include "llvm/IR/DataLayout.h"

using namespace mlir;
using namespace mlir::LLVM;

FloatType mlir::LLVM::detail::getFloatType(MLIRContext *context,
                                           unsigned width) {
  switch (width) {
  case 16:
    return Float16Type::get(context);
  case 32:
    return Float32Type::get(context);
  case 64:
    return Float64Type::get(context);
  case 80:
    return Float80Type::get(context);
  case 128:
    return Float128Type::get(context);
  default:
    return {};
  }
}

DataLayoutSpecInterface
mlir::translateDataLayout(const llvm::DataLayout &layout,
                          MLIRContext *context) {
  return LLVM::detail::importDataLayout(layout, context, std::nullopt);
}

DataLayoutSpecInterface
mlir::LLVM::detail::importDataLayout(const llvm::DataLayout &layout,
                                     MLIRContext *context,
                                     std::optional<Location> loc) {
  Builder builder(context);
  SmallVector<DataLayoutEntryInterface> entries;

  // LLVM alignments are in bytes. DLTI records them in bits.
  auto inBits = [](llvm::Align alignment) { return alignment.value() * 8; };
  auto addType = [&](Type type, ArrayRef<uint64_t> values) {
    VectorType shape = VectorType::get({static_cast<int64_t>(values.size())},
                                       builder.getI64Type());
    entries.push_back(DataLayoutEntryAttr::get(
        type, DenseIntElementsAttr::get(shape, values)));
  };

  auto addEntry = [&](StringRef key, Attribute value) {
    entries.push_back(
        DataLayoutEntryAttr::get(builder.getStringAttr(key), value));
  };
  auto addAlignment = [&](StringRef prefix,
                          const llvm::DataLayout::PrimitiveSpec &spec) {
    auto key = StringAttr::get(context, Twine(prefix) + Twine(spec.BitWidth));
    auto value = builder.getDenseI64ArrayAttr(
        {static_cast<int64_t>(inBits(spec.ABIAlign)),
         static_cast<int64_t>(inBits(spec.PrefAlign))});
    entries.push_back(DataLayoutEntryAttr::get(key, value));
  };

  // Use LLVM's effective specifications. In particular, an implicit i1
  // alignment must continue to follow the next larger integer width.
  for (const llvm::DataLayout::PrimitiveSpec &spec : layout.getIntegerSpecs())
    addType(builder.getIntegerType(spec.BitWidth),
            {inBits(spec.ABIAlign), inBits(spec.PrefAlign)});
  for (const llvm::DataLayout::PrimitiveSpec &spec : layout.getFloatSpecs()) {
    if (FloatType type = getFloatType(context, spec.BitWidth))
      addType(type, {inBits(spec.ABIAlign), inBits(spec.PrefAlign)});
    else
      addAlignment(LLVMDialect::kFloatAlignmentPrefix, spec);
  }
  for (const llvm::DataLayout::PointerSpec &spec : layout.getPointerSpecs()) {
    if (loc && !spec.AddrSpaceName.empty())
      emitWarning(*loc, "ignoring name '")
          << spec.AddrSpaceName << "' for address space " << spec.AddrSpace;
    if (loc && (spec.HasExternalState || spec.HasUnstableRepresentation ||
                !spec.NullPtrValue.isZero()))
      emitWarning(*loc, "unhandled pointer properties for address space ")
          << spec.AddrSpace;
    addType(LLVMPointerType::get(context, spec.AddrSpace),
            {spec.BitWidth, inBits(spec.ABIAlign), inBits(spec.PrefAlign),
             spec.IndexBitWidth});
  }
  for (const llvm::DataLayout::PrimitiveSpec &spec : layout.getVectorSpecs())
    addAlignment(LLVMDialect::kVectorAlignmentPrefix, spec);
  if (layout.vectorsAreElementAligned())
    addEntry(LLVMDialect::kVectorElementAlignment, builder.getUnitAttr());

  // The empty literal struct is the layout key for all LLVM structs.
  addType(LLVMStructType::getLiteral(context, {}),
          {inBits(layout.getAggregateABIAlignment()),
           inBits(layout.getAggregatePrefAlignment())});

  addEntry(DLTIDialect::kDataLayoutEndiannessKey,
           builder.getStringAttr(layout.isLittleEndian()
                                     ? DLTIDialect::kDataLayoutEndiannessLittle
                                     : DLTIDialect::kDataLayoutEndiannessBig));
  if (StringRef mode = layout.getManglingMode(); !mode.empty())
    addEntry(DLTIDialect::kDataLayoutManglingModeKey,
             builder.getStringAttr(mode));

  auto addAddressSpace = [&](StringRef key, unsigned space) {
    if (space != 0)
      addEntry(key, builder.getIntegerAttr(builder.getIntegerType(64, false),
                                           space));
  };
  addAddressSpace(DLTIDialect::kDataLayoutProgramMemorySpaceKey,
                  layout.getProgramAddressSpace());
  addAddressSpace(DLTIDialect::kDataLayoutGlobalMemorySpaceKey,
                  layout.getDefaultGlobalsAddressSpace());
  addAddressSpace(DLTIDialect::kDataLayoutAllocaMemorySpaceKey,
                  layout.getAllocaAddrSpace());

  if (llvm::MaybeAlign alignment = layout.getStackAlignment())
    addEntry(DLTIDialect::kDataLayoutStackAlignmentKey,
             builder.getI64IntegerAttr(inBits(*alignment)));
  if (llvm::MaybeAlign alignment = layout.getFunctionPtrAlign()) {
    bool dependent =
        layout.getFunctionPtrAlignType() ==
        llvm::DataLayout::FunctionPtrAlignType::MultipleOfFunctionAlign;
    addEntry(DLTIDialect::kDataLayoutFunctionPointerAlignmentKey,
             FunctionPointerAlignmentAttr::get(context, inBits(*alignment),
                                               dependent));
  }
  if (ArrayRef<unsigned> widths = layout.getLegalIntWidths(); !widths.empty()) {
    SmallVector<int32_t> values(widths.begin(), widths.end());
    addEntry(DLTIDialect::kDataLayoutLegalIntWidthsKey,
             builder.getDenseI32ArrayAttr(values));
  }
  return DataLayoutSpecAttr::get(context, entries);
}
