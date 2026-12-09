//===- Common.h - Shared types for IR2Vec/MIR2Vec tools -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains shared types, constants and helpers used by both the
/// IR2Vec and MIR2Vec tool implementations. It has no dependency on either the
/// LLVM IR or Machine IR APIs, making it safe to include from either side.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_TOOLS_LLVM_IR2VEC_UTILS_COMMON_H
#define LLVM_TOOLS_LLVM_IR2VEC_UTILS_COMMON_H

#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <string>
#include <vector>

namespace llvm {

/// Tool name for error reporting
static const char *ToolName = "llvm-ir2vec";

/// Specifies the granularity at which embeddings are generated.
enum EmbeddingLevel {
  InstructionLevel, // Generate instruction-level embeddings
  BasicBlockLevel,  // Generate basic block-level embeddings
  FunctionLevel     // Generate function-level embeddings
};

/// Represents a single knowledge graph triplet (Head, Relation, Tail)
/// where indices reference entities in an EntityList
struct Triplet {
  unsigned Head = 0;     ///< Index of the head entity in the entity list
  unsigned Tail = 0;     ///< Index of the tail entity in the entity list
  unsigned Relation = 0; ///< Relation type (see RelationType enum)
};

/// Result structure containing all generated triplets and metadata
struct TripletResult {
  unsigned MaxRelation =
      0; ///< Highest relation index used (for ArgRelation + N)
  std::vector<Triplet> Triplets; ///< Collection of all generated triplets

  /// Appends the triplets of \p Other and updates MaxRelation.
  void append(const TripletResult &Other) {
    MaxRelation = std::max(MaxRelation, Other.MaxRelation);
    Triplets.insert(Triplets.end(), Other.Triplets.begin(),
                    Other.Triplets.end());
  }
};

/// Entity mappings: [entity_name]
using EntityList = std::vector<std::string>;

/// Functionality shared by IR2VecTool and MIR2VecTool.
class TripletGeneratorBase {
public:
  /// Operands at index \p N or above share the relation ArgN in generated
  /// triplets, so that rare instructions with many operands do not introduce
  /// a long tail of relations. 0 means no limit.
  void setMaxArgIndex(unsigned N) { MaxArgIndex = N; }

protected:
  /// Operands at this index or above share one Arg relation (0 = no limit).
  unsigned MaxArgIndex = 0;

  /// Returns the relation of the operand at index \p ArgIndex, where
  /// \p ArgRelation is the relation of the first operand.
  unsigned getArgRelation(unsigned ArgRelation, unsigned ArgIndex) const {
    if (MaxArgIndex)
      ArgIndex = std::min(ArgIndex, MaxArgIndex);
    return ArgRelation + ArgIndex;
  }

  /// Writes a MAX_RELATION=N header followed by one
  /// "head<TAB>tail<TAB>relation" line per triplet.
  static void writeTriplets(const TripletResult &Result, raw_ostream &OS) {
    OS << "MAX_RELATION=" << Result.MaxRelation << '\n';
    for (const auto &T : Result.Triplets)
      OS << T.Head << '\t' << T.Tail << '\t' << T.Relation << '\n';
  }

  /// Writes the number of entities followed by one "entity<TAB>id" line per
  /// entity. Writes nothing if \p Entities is empty.
  static void writeEntities(const EntityList &Entities, raw_ostream &OS) {
    if (Entities.empty())
      return;
    OS << Entities.size() << "\n";
    for (unsigned EntityID = 0; EntityID < Entities.size(); ++EntityID)
      OS << Entities[EntityID] << '\t' << EntityID << '\n';
  }
};

} // namespace llvm

#endif // LLVM_TOOLS_LLVM_IR2VEC_UTILS_COMMON_H
