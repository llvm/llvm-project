//===-- ClangIRAnalysisWarnings.td - ClangIR analysis warnings ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The analysis-based warnings ClangIR can issue instead of Clang's CFG. Each
// is a value of -fclangir-analysis-warnings= and an enumerator of
// clang::ClangIRAnalysisWarning.
//
//===----------------------------------------------------------------------===//

class ClangIRAnalysisWarning<string enumerator, string spelling> {
  string Enumerator = enumerator;
  string Spelling = spelling;
}

def : ClangIRAnalysisWarning<"ReturnType", "return-type">;
