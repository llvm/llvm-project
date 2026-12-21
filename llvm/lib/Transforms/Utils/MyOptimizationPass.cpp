#include "llvm/Transforms/Utils/MyOptimizationPass.h"
#include "llvm/IR/Function.h"

using namespace llvm;

PreservedAnalyses MyOptimizationPass::run(Function &F,
    FunctionAnalysisManager &AM) {

  SmallVector<std::pair<Instruction*, Instruction*>> Replacements;

  for (BasicBlock &BB : F) {
    for (auto It = BB.begin(); It != BB.end(); It++) {
      Instruction& I = *It;

      // (1) is mul 
      if (I.getOpcode() != Instruction::Mul) {
        continue;
      }

      // safe to downcast because it's a mul
      auto *BO = cast<BinaryOperator>(&I); 
      Value *Op0 = BO->getOperand(0);
      Value *Op1 = BO->getOperand(1);

      // (2) two integer operands, produces an integer
      if (!(BO->getType()->isIntegerTy() && Op0->getType()->isIntegerTy() 
            && Op1->getType()->isIntegerTy())) {
        continue;
      }

      // (3) one of the operands is a constant
      ConstantInt *C0 = dyn_cast<ConstantInt>(Op0);
      ConstantInt *C1 = dyn_cast<ConstantInt>(Op1);
      if (C0 == nullptr && C1 == nullptr) {
        continue;
      }

      // (4) one of the const int operands should a power of 2
      bool C0IsPow2 = (C0 != nullptr && (C0->getValue()).isPowerOf2());
      bool C1IsPow2 = (C1 != nullptr && (C1->getValue()).isPowerOf2());
      if (!(C0IsPow2 || C1IsPow2)) {
        continue;
      }

      // one of the operands is a constant integer whose value is a power of 2
      // i need that operands to be the second one
      // swap if not the case
      if (!C1IsPow2) {
        std::swap(Op0, Op1);
        std::swap(C0, C1);
      }

      unsigned ShiftAmount = (C1->getValue()).logBase2();
      auto *ShiftConst = ConstantInt::get(C1->getType(), ShiftAmount);
      auto *Shl = BinaryOperator::CreateShl(Op0, ShiftConst, BO->getName(), It);
      // now the instruction is inserted in the same block,
      // before the instruction it is replacing 
      // erasing the instruction right here, would invalidate the iterator
      // used by the for loop
      Replacements.emplace_back(&I, Shl);
    }

    for (auto [Replace, With] : Replacements) {
      Replace->replaceAllUsesWith(With);
      Replace->eraseFromParent();
    }
  }

  return PreservedAnalyses::all();
}
