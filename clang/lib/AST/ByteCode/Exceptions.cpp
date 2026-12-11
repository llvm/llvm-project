//===-------------------------- Exceptions.cpp ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Exceptions.h"
#include "Block.h"

using namespace clang;
using namespace clang::interp;

OptPrimType ThrowValue::getPrimType() const {
  if (B->getDescriptor()->isPrimitive())
    return B->getDescriptor()->getPrimType();
  return std::nullopt;
}

llvm::raw_ostream &clang::interp::operator<<(llvm::raw_ostream &OS,
                                             const ThrowValue &V) {
  OS << "ThrownValue {" << V.B << " ";
  V.B->getDescriptor()->dump(OS);
  OS << ", Type " << V.Ty << ", Caught: " << V.Caught
     << ", Rethrown: " << V.Rethrown << ", handlers: " << V.Handlers << "}";
  return OS;
}
