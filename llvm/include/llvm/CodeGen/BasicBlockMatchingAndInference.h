//===- llvm/CodeGen/BasicBlockMatchingAndInference.h ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Infer weights for all basic blocks using matching and inference.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CODEGEN_BASIC_BLOCK_AND_INFERENCE_H
#define LLVM_CODEGEN_BASIC_BLOCK_AND_INFERENCE_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/Compiler.h"
#include <optional>
#include <utility>

namespace llvm {

class MachineBasicBlock;
class MachineFunction;

class BasicBlockMatchingAndInferenceResult {
public:
  using Edge = std::pair<const MachineBasicBlock *, const MachineBasicBlock *>;
  using BlockWeightMap = DenseMap<const MachineBasicBlock *, uint64_t>;
  using EdgeWeightMap = DenseMap<Edge, uint64_t>;

  struct WeightInfo {
    // Weight of basic blocks.
    BlockWeightMap BlockWeights;
    // Weight of edges.
    EdgeWeightMap EdgeWeights;
  };

  BasicBlockMatchingAndInferenceResult() = default;
  explicit BasicBlockMatchingAndInferenceResult(
      std::optional<WeightInfo> Weights)
      : Weights(std::move(Weights)) {}

  const std::optional<WeightInfo> &getWeightInfo() const { return Weights; }

private:
  std::optional<WeightInfo> Weights;
};

class BasicBlockMatchingAndInferenceAnalysis
    : public AnalysisInfoMixin<BasicBlockMatchingAndInferenceAnalysis> {
  friend AnalysisInfoMixin<BasicBlockMatchingAndInferenceAnalysis>;
  LLVM_ABI static AnalysisKey Key;

public:
  using Result = BasicBlockMatchingAndInferenceResult;

  LLVM_ABI Result run(MachineFunction &MF,
                      MachineFunctionAnalysisManager &MFAM);
};

class LLVM_ABI BasicBlockMatchingAndInferenceLegacy
    : public MachineFunctionPass {
public:
  static char ID;
  BasicBlockMatchingAndInferenceLegacy();

  StringRef getPassName() const override {
    return "Basic Block Matching and Inference";
  }

  const BasicBlockMatchingAndInferenceResult &
  getResult(StringRef FuncName) const;

protected:
  void getAnalysisUsage(AnalysisUsage &AU) const override;

  bool runOnMachineFunction(MachineFunction &F) override;

private:
  StringMap<BasicBlockMatchingAndInferenceResult> ProgramResults;
};

} // end namespace llvm

#endif // LLVM_CODEGEN_BASIC_BLOCK_AND_INFERENCE_H
