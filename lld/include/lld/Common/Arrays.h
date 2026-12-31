//===- Arrays.h ------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_ARRAYS_H
#define LLD_ARRAYS_H

#include "llvm/ADT/ArrayRef.h"

#include <vector>

namespace lld {
// Split one array into small pieces.
template <class T>
std::vector<llvm::ArrayRef<T>> split(llvm::ArrayRef<T> arr, size_t chunkSize) {
  std::vector<llvm::ArrayRef<T>> ret;
  while (arr.size() > chunkSize) {
    ret.push_back(arr.take_front(chunkSize));
    arr = arr.drop_front(chunkSize);
  }
  if (!arr.empty())
    ret.push_back(arr);
  return ret;
}
} // namespace lld

#endif
