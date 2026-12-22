//===--- AttrDocTable.cpp - implements Attr::getDocumentation() -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file contains out-of-line methods for Attr classes.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/Attr.h"
#include "llvm/ADT/StringRef.h"

llvm::StringRef clang::Attr::getDocumentation(clang::attr::Kind K) {
  static constexpr struct {
#define ATTR_DOC_STR(ATTR, STR) char ATTR[sizeof(STR)];
#include "AttrDocTable.inc"
#undef ATTR_DOC_STR
  } StrTab = {
#define ATTR_DOC_STR(ATTR, STR) STR,
#include "AttrDocTable.inc"
#undef ATTR_DOC_STR
  };

  static constexpr uint32_t Offsets[] = {
#define ATTR(NAME) offsetof(decltype(StrTab), NAME),
#include "clang/Basic/AttrList.inc"
  };

  if (K < (int)std::size(Offsets))
    return llvm::StringRef((const char *)&StrTab + Offsets[K]);
  return "";
}
