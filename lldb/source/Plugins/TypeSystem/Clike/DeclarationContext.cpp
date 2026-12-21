//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DeclarationContext.h"

using namespace lldb_private::clike;

char DeclarationContext::ID;
char GlobalScope::ID;

DeclarationContext::~DeclarationContext() = default;

const DeclarationContext *GlobalScope::GetParent() const { return nullptr; }

std::string GlobalScope::GetQualifiedName() const { return std::string(); }

std::string lldb_private::clike::QualifyName(const DeclarationContext *scope,
                                             llvm::StringRef name) {
  std::string qualified = scope ? scope->GetQualifiedName() : std::string();
  if (qualified.empty())
    return name.str();
  qualified += "::";
  qualified += name;
  return qualified;
}
