//===- Dominators.cpp - Implementation of dominators tree for Clang CFG ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/Dominators.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/raw_ostream.h"

namespace clang {

template <>
void CFGDominatorTreeImpl</*IsPostDom=*/true>::anchor() {}

template <>
void CFGDominatorTreeImpl</*IsPostDom=*/false>::anchor() {}

LLVM_DUMP_METHOD void ControlDependencyCalculator::dump() {
  CFG *cfg = PostDomTree.getCFG();
  llvm::errs() << "Control dependencies (Node#,Dependency#):\n";
  for (CFGBlock *BB : *cfg) {

    assert(BB &&
           "LLVM's Dominator tree builder uses nullpointers to signify the "
           "virtual root!");

    for (CFGBlock *isControlDependency : getControlDependencies(BB))
      llvm::errs() << "(" << BB->getBlockID() << ","
                   << isControlDependency->getBlockID() << ")\n";
  }
}

} // end of namespace clang
