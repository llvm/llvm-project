//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements a model runner wrapping an EmitC compiled ML model.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_ANALYSIS_EMITCMODELRUNNER_H
#define LLVM_ANALYSIS_EMITCMODELRUNNER_H

#include "llvm/Analysis/MLModelRunner.h"
#include "llvm/Analysis/TensorSpec.h"

#include <memory>
#include <type_traits>

namespace llvm {

template <class TGen> class EmitCModelRunner final : public MLModelRunner {
public:
  /// Returns nullptr if an input size does not match the compiled model.
  template <class FType>
  static std::unique_ptr<EmitCModelRunner>
  createAndEnsureValid(LLVMContext &Ctx, const FType &InputSpec) {
    std::unique_ptr<EmitCModelRunner> Runner(
        new EmitCModelRunner(Ctx, InputSpec.size()));
    for (auto [I, Spec] : llvm::enumerate(InputSpec))
      if (!Runner->populateTensor(I, Spec))
        return nullptr;
    return Runner;
  }

  ~EmitCModelRunner() override = default;

  static bool classof(const MLModelRunner *R) {
    return R->getKind() == MLModelRunner::Kind::Release;
  }

protected:
  void *evaluateUntyped() override { return evaluateImpl(); }

private:
  EmitCModelRunner(LLVMContext &Ctx, size_t NumInputs)
      : MLModelRunner(Ctx, MLModelRunner::Kind::Release, NumInputs) {}

  bool populateTensor(size_t Pos, const TensorSpec &Spec) {
    void *Buffer = nullptr;
    auto It = CompiledModel.reflectionMap.find(Spec.name());
    if (It != CompiledModel.reflectionMap.end()) {
      const size_t ModelSize = It->second.second;
      if (ModelSize != Spec.getTotalTensorBufferSize()) {
        Ctx.emitError("The compiled model expects " + Twine(ModelSize) +
                      " bytes for input '" + Spec.name() + "', but " +
                      Twine(Spec.getTotalTensorBufferSize()) +
                      " were requested.");
        return false;
      }
      Buffer = static_cast<void *>(It->second.first);
    }
    setUpBufferForTensor(Pos, Spec, Buffer);
    return true;
  }

  using ResultType = decltype(std::declval<TGen>()());
  static_assert(!std::is_void_v<ResultType>,
                "EmitCModelRunner models must return a non-void result.");

  void *evaluateImpl() {
    Result = CompiledModel();
    return &Result;
  }

  ResultType Result = {};
  TGen CompiledModel = {};
};

} // namespace llvm

#endif // LLVM_ANALYSIS_EMITCMODELRUNNER_H
