//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def SandboxIROptions : OptionsStruct;

defm : BoolField<"sb-print-after-all", "false",
  "Print IR after each pass in the Sandbox IR pipeline">;

defm : BoolField<"sb-print-before-all", "false",
  "Print IR before each pass in the Sandbox IR pipeline">;

