//===-- Mathvec.td - LLVM libc vector math ABI -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// Describes a fixed-width, unmasked LLVM-Libc Mathvec export.
// TODO: Expand to scalable/masked routines.
class MathvecABI<string prefix, int lanes, string arguments,
                 bit aarch64VectorPCS = false> {
  string RecordName = NAME;
  string SymbolPrefix = prefix;
  int Lanes = lanes;
  string Arguments = arguments;
  bit AArch64VectorPCS = aarch64VectorPCS;
}

class MathvecExport<string scalar, MathvecABI abi> {
  string Scalar = scalar;
  MathvecABI ABI = abi;
  string Symbol = abi.SymbolPrefix # scalar;
}


// X86 ISAs
def X86SSE2 : MathvecABI<"_LMVbN4v_", 4, "v">;
def X86AVX2 : MathvecABI<"_LMVdN8v_", 8, "v">;
def X86AVX512 : MathvecABI<"_LMVeN16v_", 16, "v">;

// AArch64 ISAs
def AArch64AdvSIMD : MathvecABI<"_LMVnN4v_", 4, "v", /*aarch64VectorPCS=*/true>;

defvar MathvecABIs = [X86SSE2, X86AVX2, X86AVX512, AArch64AdvSIMD];


// All routines supported by generic implementation
defvar MathvecFunctions = [
  "acosf", "acoshf", "acospif", "asinf", "asinhf", "asinpif",
  "atanf", "atanhf", "cbrtf", "cosf", "coshf", "cospif",
  "erff", "exp10f", "exp10m1f", "exp2f", "exp2m1f", "expf",
  "expm1f", "log10f", "log1pf", "log2f", "logf", "rsqrtf",
  "sinf", "sinhf", "sinpif", "sqrtf", "tanf", "tanhf",
  "tanpif"
];


foreach ABI = MathvecABIs in
  foreach Scalar = MathvecFunctions in
    def ABI # "_" # Scalar : MathvecExport<Scalar, ABI>;
