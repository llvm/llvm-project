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

#include "MCTargetDesc/SPIRVBaseInfo.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"

namespace llvm {

//===----------------------------------------------------------------------===//
// OpenCL Metadata
//

MDString *getOCLKernelArgAccessQual(const Function &F, unsigned ArgIdx);
MDString *getOCLKernelArgName(const Function &F, unsigned ArgIdx);

struct SPIRVMemoryModel {
  SPIRV::AddressingModel::AddressingModel AddressingModel;
  SPIRV::MemoryModel::MemoryModel MemoryModel;
};

/// Parses the addressing and memory model operands from a spirv.MemoryModel
/// named metadata node, or returns an error if malformed or unknown.
Expected<SPIRVMemoryModel> getSPIRVMemoryModel(const NamedMDNode &MemModel);

} // namespace llvm
#endif // LLVM_LIB_TARGET_SPIRV_SPIRVMETADATA_H
