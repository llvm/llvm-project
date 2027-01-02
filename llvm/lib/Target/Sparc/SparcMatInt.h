//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_SPARC_SPARCMATINT_H
#define LLVM_LIB_TARGET_SPARC_SPARCMATINT_H

#include "llvm/ADT/SmallVector.h"
#include <cstdint>

namespace llvm::SparcMatInt {

struct Inst {
  unsigned Opc;
  int64_t Imm;
  // The register operands, as indices of earlier instructions in the
  // sequence. Src1 is %g0 when it is -1.
  int Src1 = -1;
  int Src2 = -1;
};
using InstSeq = SmallVector<Inst, 8>;

/// Returns a sequence of V9 instructions that materializes \p Val in a 64-bit
/// register. The last instruction produces the value.
InstSeq generateInstSeq(int64_t Val);

} // namespace llvm::SparcMatInt

#endif
