//===- llvm/IR/StructuralHash.h - IR Hashing --------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides hashing of the LLVM IR structure to be used to check
// Passes modification status.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_IR_STRUCTURALHASH_H
#define LLVM_IR_STRUCTURALHASH_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/StableHashing.h"
#include "llvm/IR/Instruction.h"
#include "llvm/Support/Compiler.h"
#include <cstdint>

namespace llvm {

class Function;
class Module;
class Type;

struct StructuralHashCache {
  DenseMap<Type *, stable_hash> TypeCache;
};

/// Returns a hash of the function \p F.
/// \param F The function to hash.
/// \param DetailedHash Whether or not to encode additional information in the
/// hash. The additional information added into the hash when this flag is set
/// to true includes instruction and operand type information.
/// \param Cache Optional cache for reuse across calls.
// TODO: Use camelCase
LLVM_ABI stable_hash StructuralHash(const Function &F,
                                    bool DetailedHash = false,
                                    StructuralHashCache *Cache = nullptr);

/// Returns a hash of the global variable \p G.
/// \param SourceQualifyLocalGlobals Whether to combine the hash of a global
/// with local linkage with the source file name of its module. Such globals
/// are hashed by name, and the same name in different modules denotes
/// different storage; qualifying with the source lets clients that compare
/// hashes across modules tell them apart. Globals hashed by content are not
/// affected.
/// \param Cache Optional cache for reuse across calls.
LLVM_ABI stable_hash StructuralHash(const GlobalVariable &G,
                                    bool SourceQualifyLocalGlobals = false,
                                    StructuralHashCache *Cache = nullptr);

/// Returns a hash of the module \p M by hashing all functions and global
/// variables contained within. \param M The module to hash. \param DetailedHash
/// Whether or not to encode additional information in the function hashes that
/// composed the module hash.
/// \param Cache Optional cache for reuse across calls.
LLVM_ABI stable_hash StructuralHash(const Module &M, bool DetailedHash = false,
                                    StructuralHashCache *Cache = nullptr);

/// The pair of an instruction index and a operand index.
using IndexPair = std::pair<unsigned, unsigned>;

/// A map from an instruction index to an instruction pointer.
using IndexInstrMap = MapVector<unsigned, Instruction *>;

/// A map from an IndexPair to a stable hash.
using IndexOperandHashMapType = DenseMap<IndexPair, stable_hash>;

/// A function that takes an instruction and an operand index and returns true
/// if the operand should be ignored in the function hash computation.
using IgnoreOperandFunc = std::function<bool(const Instruction *, unsigned)>;

struct FunctionHashInfo {
  /// A hash value representing the structural content of the function
  stable_hash FunctionHash;
  /// A mapping from instruction indices to instruction pointers
  std::unique_ptr<IndexInstrMap> IndexInstruction;
  /// A mapping from pairs of instruction indices and operand indices
  /// to the hashes of the operands. This can be used to analyze or
  /// reconstruct the differences in ignored operands
  std::unique_ptr<IndexOperandHashMapType> IndexOperandHashMap;

  FunctionHashInfo(stable_hash FuntionHash,
                   std::unique_ptr<IndexInstrMap> IndexInstruction,
                   std::unique_ptr<IndexOperandHashMapType> IndexOperandHashMap)
      : FunctionHash(FuntionHash),
        IndexInstruction(std::move(IndexInstruction)),
        IndexOperandHashMap(std::move(IndexOperandHashMap)) {}
};

/// Computes a structural hash of a given function, considering the structure
/// and content of the function's instructions while allowing for selective
/// ignoring of certain operands based on custom criteria. This hash can be used
/// to identify functions that are structurally similar or identical, which is
/// useful in optimizations, deduplication, or analysis tasks.
/// \param F The function to hash.
/// \param IgnoreOp A callable that takes an instruction and an operand index,
/// and returns true if the operand should be ignored in the hash computation.
/// \param SourceQualifyLocalGlobals Whether to qualify the hashes of globals
/// with local linkage with their module's source file name.
/// \param Cache Optional cache for reuse across calls.
/// \return A FunctionHashInfo structure
LLVM_ABI FunctionHashInfo
StructuralHashWithDifferences(const Function &F, IgnoreOperandFunc IgnoreOp,
                              bool SourceQualifyLocalGlobals = false,
                              StructuralHashCache *Cache = nullptr);

} // end namespace llvm

#endif
