//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

include "llvm/Option/LibraryOptions.td"

def AMDGPUMCOptions : OptionsStruct<prefix = "amdgpu-">;

let Flags = [HelpHidden] in
defm : BoolField<"amdgpu-asm-warn-async-barrier-replay", "true",
  "Warn about async barrier arrivals without a recognized replay workaround in assembly">;
