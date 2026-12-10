//===--- SPIRVMetadata.h ---- IR Metadata Parsing Funcs ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains functions needed for parsing LLVM IR metadata relevant
// to the SPIR-V target.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_SPIRV_SPIRVMETADATA_H
#define LLVM_LIB_TARGET_SPIRV_SPIRVMETADATA_H

#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include <cstdint>
#include <optional>
#include <utility>

namespace llvm {

//===----------------------------------------------------------------------===//
// OpenCL Metadata
//

MDString *getOCLKernelArgAccessQual(const Function &F, unsigned ArgIdx);
MDString *getOCLKernelArgName(const Function &F, unsigned ArgIdx);

// Returns the addressing and memory model operands from spirv.MemoryModel, or
// std::nullopt if the metadata is absent or malformed.
std::optional<std::pair<uint32_t, uint32_t>>
getSPIRVMemoryModel(const Module &M);

} // namespace llvm
#endif // LLVM_LIB_TARGET_SPIRV_SPIRVMETADATA_H
