#ifndef LLVM_IR_CONSTANTRANGEMAP_H
#define LLVM_IR_CONSTANTRANGEMAP_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/ConstantRange.h"

#include <utility>

namespace llvm {

template <typename T>
class ConstantRangeMap {
  SmallVector<std::pair<ConstantRange, T>> Ranges;
  T Default;

public:
  void insert(const ConstantRange &Range, const T &Value);
};

} // namespace llvm

#endif // LLVM_IR_CONSTANTRANGEMAP_H