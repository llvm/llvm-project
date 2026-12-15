//===- MathToEmitC.h - Math to EmitC Patterns -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_CONVERSION_MATHTOEMITC_MATHTOEMITC_H
#define MLIR_CONVERSION_MATHTOEMITC_MATHTOEMITC_H
namespace mlir {
class DialectRegistry;
class RewritePatternSet;
namespace emitc {

/// Enum to specify the language target for EmitC code generation.
enum class LanguageTarget { c99, cpp11 };

} // namespace emitc

/// Populate patterns that lower Math operations to EmitC. A caller running on a
/// module can enable insertion of the required standard headers.
void populateConvertMathToEmitCPatterns(RewritePatternSet &patterns,
                                        emitc::LanguageTarget languageTarget,
                                        bool insertHeaders = false);

void registerConvertMathToEmitCInterface(DialectRegistry &registry);
} // namespace mlir

#endif // MLIR_CONVERSION_MATHTOEMITC_MATHTOEMITC_H
