//===- DataLayoutExporter.cpp - MLIR to LLVM data layout conversion -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Target/LLVMIR/DataLayoutTranslator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::LLVM;

FailureOr<llvm::DataLayout>
mlir::translateDataLayout(const DataLayout &dataLayout, Location loc) {
  DataLayoutSpecInterface attribute = dataLayout.getCombinedSpec();
  if (!attribute)
    return llvm::DataLayout();

  // Translate layout entries with identifier keys.
  std::string llvmDataLayout;
  llvm::raw_string_ostream layoutStream(llvmDataLayout);
  for (DataLayoutEntryInterface entry : attribute.getEntries()) {
    auto key = llvm::dyn_cast_if_present<StringAttr>(entry.getKey());
    if (!key)
      continue;
    if (key.getValue() == DLTIDialect::kDataLayoutEndiannessKey) {
      auto value = cast<StringAttr>(entry.getValue());
      bool isLittleEndian =
          value.getValue() == DLTIDialect::kDataLayoutEndiannessLittle;
      layoutStream << "-" << (isLittleEndian ? "e" : "E");
      continue;
    }
    if (key.getValue() == DLTIDialect::kDataLayoutManglingModeKey) {
      auto value = cast<StringAttr>(entry.getValue());
      layoutStream << "-m:" << value.getValue();
      continue;
    }
    if (key.getValue() == DLTIDialect::kDataLayoutProgramMemorySpaceKey) {
      auto value = cast<IntegerAttr>(entry.getValue());
      uint64_t space = value.getValue().getZExtValue();
      // Skip the default address space.
      if (space == 0)
        continue;
      layoutStream << "-P" << space;
      continue;
    }
    if (key.getValue() == DLTIDialect::kDataLayoutGlobalMemorySpaceKey) {
      auto value = cast<IntegerAttr>(entry.getValue());
      uint64_t space = value.getValue().getZExtValue();
      // Skip the default address space.
      if (space == 0)
        continue;
      layoutStream << "-G" << space;
      continue;
    }
    if (key.getValue() == DLTIDialect::kDataLayoutAllocaMemorySpaceKey) {
      auto value = cast<IntegerAttr>(entry.getValue());
      uint64_t space = value.getValue().getZExtValue();
      // Skip the default address space.
      if (space == 0)
        continue;
      layoutStream << "-A" << space;
      continue;
    }
    if (key.getValue() == DLTIDialect::kDataLayoutStackAlignmentKey) {
      auto value = cast<IntegerAttr>(entry.getValue());
      uint64_t alignment = value.getValue().getZExtValue();
      // Skip the default stack alignment.
      if (alignment == 0)
        continue;
      layoutStream << "-S" << alignment;
      continue;
    }
    if (key.getValue() == DLTIDialect::kDataLayoutFunctionPointerAlignmentKey) {
      auto value = cast<FunctionPointerAlignmentAttr>(entry.getValue());
      uint64_t alignment = value.getAlignment();
      // Skip the default function pointer alignment.
      if (alignment == 0)
        continue;
      layoutStream << "-F" << (value.getFunctionDependent() ? "n" : "i")
                   << alignment;
      continue;
    }
    if (key.getValue() == DLTIDialect::kDataLayoutLegalIntWidthsKey) {
      layoutStream << "-n";
      llvm::interleave(
          cast<DenseI32ArrayAttr>(entry.getValue()).asArrayRef(), layoutStream,
          [&](int32_t val) { layoutStream << val; }, ":");
      continue;
    }
    // Pointer properties are emitted together with the size and alignment.
    if (StringRef space = key.getValue();
        space.consume_front(LLVMDialect::kPointerPropertiesPrefix)) {
      unsigned addressSpace;
      if (space.getAsInteger(10, addressSpace) ||
          !dataLayout.hasExactTypeEntry(
              LLVMPointerType::get(key.getContext(), addressSpace)))
        return emitError(loc)
               << "pointer properties require a layout entry for "
               << "address space " << space;
      continue;
    }
    if (key.getValue() == LLVMDialect::kVectorElementAlignment) {
      layoutStream << "-ve";
      continue;
    }
    StringRef width = key.getValue();
    bool isVector = width.consume_front(LLVMDialect::kVectorAlignmentPrefix);
    if (isVector || width.consume_front(LLVMDialect::kFloatAlignmentPrefix)) {
      auto alignments = cast<DenseI64ArrayAttr>(entry.getValue());
      layoutStream << "-" << (isVector ? 'v' : 'f') << width << ":"
                   << alignments[0];
      if (alignments[0] != alignments[1])
        layoutStream << ":" << alignments[1];
      continue;
    }
    emitError(loc) << "unsupported data layout key " << key;
    return failure();
  }

  // Go through the list of entries to check which types are explicitly
  // specified in entries. Where possible, data layout queries are used instead
  // of directly inspecting the entries.
  for (DataLayoutEntryInterface entry : attribute.getEntries()) {
    auto type = llvm::dyn_cast_if_present<Type>(entry.getKey());
    if (!type)
      continue;
    // Data layout for the index type is irrelevant at this point.
    if (isa<IndexType>(type))
      continue;
    layoutStream << "-";
    LogicalResult result =
        llvm::TypeSwitch<Type, LogicalResult>(type)
            .Case<IntegerType, Float16Type, Float32Type, Float64Type,
                  Float80Type, Float128Type>([&](Type type) -> LogicalResult {
              if (auto intType = dyn_cast<IntegerType>(type)) {
                if (intType.getSignedness() != IntegerType::Signless)
                  return emitError(loc)
                         << "unsupported data layout for non-signless integer "
                         << intType;
                layoutStream << "i";
              } else {
                layoutStream << "f";
              }
              uint64_t size = dataLayout.getTypeSizeInBits(type);
              uint64_t abi = dataLayout.getTypeABIAlignment(type) * 8u;
              uint64_t preferred =
                  dataLayout.getTypePreferredAlignment(type) * 8u;
              layoutStream << size << ":" << abi;
              if (abi != preferred)
                layoutStream << ":" << preferred;
              return success();
            })
            .Case([&](LLVMStructType type) {
              // A packed struct always has byte ABI alignment. Query the
              // unpacked empty struct for the aggregate layout instead.
              auto aggregate =
                  LLVMStructType::getLiteral(type.getContext(), {});
              uint64_t abi = dataLayout.getTypeABIAlignment(aggregate) * 8u;
              uint64_t preferred =
                  dataLayout.getTypePreferredAlignment(aggregate) * 8u;
              layoutStream << "a:" << abi;
              if (abi != preferred)
                layoutStream << ":" << preferred;
              return success();
            })
            .Case([&](LLVMPointerType type) {
              layoutStream << "p";
              auto key =
                  StringAttr::get(type.getContext(),
                                  Twine(LLVMDialect::kPointerPropertiesPrefix) +
                                      Twine(type.getAddressSpace()));
              auto entry = attribute.getSpecForIdentifier(key);
              DictionaryAttr properties;
              if (entry) {
                properties = cast<DictionaryAttr>(entry.getValue());
                if (properties.contains("external_state"))
                  layoutStream << "e";
                if (properties.contains("unstable"))
                  layoutStream << "u";
                if (properties.contains("all_ones_null"))
                  layoutStream << "o";
              }
              layoutStream << type.getAddressSpace();
              if (properties)
                if (auto name = properties.getAs<StringAttr>("name"))
                  layoutStream << "(" << name.getValue() << ")";
              layoutStream << ":";
              uint64_t size = dataLayout.getTypeSizeInBits(type);
              uint64_t abi = dataLayout.getTypeABIAlignment(type) * 8u;
              uint64_t preferred =
                  dataLayout.getTypePreferredAlignment(type) * 8u;
              uint64_t index = *dataLayout.getTypeIndexBitwidth(type);
              layoutStream << size << ":" << abi << ":" << preferred << ":"
                           << index;
              return success();
            })
            .Default([loc](Type type) {
              return emitError(loc)
                     << "unsupported type in data layout: " << type;
            });
    if (failed(result))
      return failure();
  }
  StringRef layoutSpec(llvmDataLayout);
  layoutSpec.consume_front("-");

  auto layout = llvm::DataLayout::parse(layoutSpec);
  if (!layout)
    return emitError(loc) << llvm::toString(layout.takeError());
  return std::move(*layout);
}
