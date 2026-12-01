//===- TarWriterImpl.h - Private interface of TarWriter ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares TarWriter internals that are exposed for unit testing.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_SUPPORT_TARWRITERIMPL_H
#define LLVM_LIB_SUPPORT_TARWRITERIMPL_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Compiler.h"
#include <cstdint>

namespace llvm {
class raw_ostream;

namespace tar {
/// Writes the headers that precede the data of a file with the given path and
/// size: a ustar header, preceded by a PAX header if the path or the size does
/// not fit in the ustar header. The output is a multiple of 512 bytes.
LLVM_ABI_FOR_TEST void writeFileHeaders(raw_ostream &OS, StringRef Path,
                                        uint64_t Size);
} // namespace tar
} // namespace llvm

#endif // LLVM_LIB_SUPPORT_TARWRITERIMPL_H
