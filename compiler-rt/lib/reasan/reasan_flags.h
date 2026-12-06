//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Region-encoded address sanitizer runtime flags.
///
//===----------------------------------------------------------------------===//

#ifndef REASAN_FLAGS_H
#define REASAN_FLAGS_H

#include "sanitizer_common/sanitizer_internal_defs.h"

namespace __reasan {

struct Flags {
#define REASAN_FLAG(Type, Name, Default, Description) Type Name;
#include "reasan_flags.inc"
#undef REASAN_FLAG

  void SetDefaults();
};

extern Flags ReasanFlags;
inline Flags* flags() { return &ReasanFlags; }

void InitializeFlags();

}  // namespace __reasan

#endif  // REASAN_FLAGS_H
