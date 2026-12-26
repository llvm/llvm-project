//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/TypeSystem/Clike/TypeSystemClike.h"

#include "llvm/Support/Error.h"
#include "gtest/gtest.h"

using namespace lldb_private;

TEST(TypeSystemClikeTest, Create) {
  // TypeSystemClike implements all of TypeSystem, including the methods that
  // only exist in builds with assertions.
  auto type_system = std::make_shared<TypeSystemClike>(llvm::cantFail(
      clike::LanguageOpts::Create(llvm::Triple("x86_64-pc-linux-gnu"))));
  EXPECT_TRUE(llvm::isa<TypeSystemClike>(type_system.get()));
}
