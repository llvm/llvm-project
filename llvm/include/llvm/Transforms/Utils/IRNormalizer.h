#ifndef LLVM_TRANSFORMS_UTILS_IRNORMALIZER_H
#define LLVM_TRANSFORMS_UTILS_IRNORMALIZER_H

#include "llvm/IR/PassManager.h"

namespace llvm {

struct IRNormalizerOptions {
  /// Preserves original instruction order.
  bool PreserveOrder = false;

  /// Renames all instructions (including user-named)
  bool RenameAll = true;

  /// Folds all regular instructions (including pre-outputs)
  bool FoldPreOutputs = true;

  /// Sorts and reorders operands in commutative instructions
  bool ReorderOperands = true;
};

/// IRNormalizer aims to transform LLVM IR into normal form.
struct IRNormalizerPass : public OptionalPassInfoMixin<IRNormalizerPass> {
private:
  const IRNormalizerOptions Options;

public:
  IRNormalizerPass(IRNormalizerOptions Options = IRNormalizerOptions())
      : Options(Options) {}

  LLVM_ABI PreservedAnalyses run(Function &F,
                                 FunctionAnalysisManager &AM) const;
  LLVM_ABI void
  printPipeline(raw_ostream &OS,
                function_ref<StringRef(StringRef)> MapClassName2PassName);
};

} // namespace llvm

#endif // LLVM_TRANSFORMS_UTILS_IRNORMALIZER_H
