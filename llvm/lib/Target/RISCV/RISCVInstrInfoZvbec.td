//===-- RISCVInstrInfoZvbec.td - 'Zvbec' instructions ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the experimental 'Zvbec' (Vector Bit Expansion and
// Compression) extension.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

let Predicates = [HasStdExtZvbec], ElementsDependOn = EltDepsNone in {
  defm VBCOMPRESS_V : VALU_IV_V_X<"vbcompress", 0b001000>;
  defm VBEXPAND_V   : VALU_IV_V_X<"vbexpand", 0b001101>;
} // Predicates = [HasStdExtZvbec], ElementsDependOn = EltDepsNone
