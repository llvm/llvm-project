//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

llvm::Expected<RegisterSchema::SP> registers::ppc::BuildSchema(
    llvm::ArrayRef<RegisterDescriptor> definitions,
    llvm::ArrayRef<RegisterID> gpr, llvm::ArrayRef<RegisterID> fpr,
    llvm::ArrayRef<RegisterID> vmx, llvm::ArrayRef<RegisterID> vsx) {
  std::vector<RegisterGroup> groups = {
      MakeRegisterGroup("General Purpose Registers", "gpr", gpr),
      MakeRegisterGroup("Floating Point Registers", "fpr", fpr),
      MakeRegisterGroup("Altivec/VMX Registers", "vmx", vmx),
  };

  if (!vsx.empty())
    groups.push_back(MakeRegisterGroup("VSX Registers", "vsx", vsx));

  auto values = SelectRegisterDefinitions(definitions, groups);

  return RegisterSchema::Create(std::move(values), std::move(groups));
}
