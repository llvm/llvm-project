//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def LoongArchMCOptions : OptionsStruct<prefix = "loongarch-">;

// MCTargetDesc/LoongArchInstPrinter.cpp
defm : BoolField<"loongarch-annotate", "false",
  "Print human-readable annotations for some instructions (such as the barrier semantics of dbar hints)">;
defm : BoolField<"loongarch-no-aliases", "false",
  "Disable the emission of assembler pseudo instructions">;
defm : BoolField<"loongarch-numeric-reg", "false",
  "Print numeric register names rather than the ABI names (such as $r0 instead of $zero)">;
