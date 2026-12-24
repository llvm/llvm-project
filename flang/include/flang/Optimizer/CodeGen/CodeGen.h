//===-- Optimizer/CodeGen/CodeGen.h -- code generation ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_OPTIMIZER_CODEGEN_CODEGEN_H
#define FORTRAN_OPTIMIZER_CODEGEN_CODEGEN_H

#include "flang/Frontend/CodeGenOptions.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/raw_ostream.h"
#include <memory>
#include <string>

namespace mlir {
class SymbolTableCollection;
} // namespace mlir

namespace fir {

class LLVMTypeConverter;

struct NameUniquer;

} // namespace fir

#define GEN_PASS_DECL_FIRTOLLVMLOWERING
#define GEN_PASS_DECL_CODEGENREWRITE
#define GEN_PASS_DECL_REMATERIALIZEFIRBOXOPSPASS
#define GEN_PASS_DECL_TARGETREWRITEPASS
#define GEN_PASS_DECL_BOXEDPROCEDUREPASS
#define GEN_PASS_DECL_LOWERREPACKARRAYSPASS
#include "flang/Optimizer/CodeGen/CGPasses.h.inc"

namespace fir {

/// FIR to LLVM translation pass options.
struct FIRToLLVMPassOptions {
  // Do not fail when type descriptors are not found when translating
  // operations that use them at the LLVM level like fir.embox. Instead,
  // just use a null pointer.
  // This is useful to test translating programs manually written where a
  // frontend did not generate type descriptor data structures. However, note
  // that such programs would crash at runtime if the derived type descriptors
  // are required by the runtime, so this is only an option to help debugging.
  bool ignoreMissingTypeDescriptors = false;
  // Similar to ignoreMissingTypeDescriptors, but generate external declaration
  // for the missing type descriptor globals instead.
  bool skipExternalRttiDefinition = false;

  // Generate TBAA information for FIR types and memory accessing operations.
  bool applyTBAA = false;

  // Force the usage of a unified tbaa tree in TBAABuilder.
  bool forceUnifiedTBAATree = false;

  // If set to true, then the global variables created
  // for the derived types have been renamed to avoid usage
  // of special symbols that may not be supported by all targets.
  // The renaming is done by the CompilerGeneratedNamesConversion pass.
  // If it is true, FIR-to-LLVM pass has to use
  // fir::NameUniquer::getTypeDescriptorAssemblyName() to take
  // the name of the global variable corresponding to a derived
  // type's descriptor.
  bool typeDescriptorsRenamedForAssembly = false;

  // Name of the function to call when allocating CUDA Fortran descriptors
  // during FIR-to-LLVM lowering. Must have the same signature as
  // CUFAllocDescriptor. Empty defaults to CUFAllocDescriptor.
  std::string cudaDescriptorAllocFunction;

  // Name of the function to call when freeing CUDA Fortran descriptors
  // allocated with cudaDescriptorAllocFunction during FIR-to-LLVM lowering.
  // Must have the same signature as CUFFreeDescriptor and, like it, keep a
  // descriptor freed during a stream capture until the captured graphs are
  // destroyed. Empty defaults to CUFFreeDescriptor.
  std::string cudaDescriptorFreeFunction;

  // Specify the calculation method for complex number division used by the
  // Conversion pass of the MLIR complex dialect.
  Fortran::frontend::CodeGenOptions::ComplexRangeKind ComplexRange =
      Fortran::frontend::CodeGenOptions::ComplexRangeKind::CX_Full;

  // Suffix appended to the libc allocator name (malloc, free, aligned_alloc,
  // posix_memalign) for allocations marked with a heap allocation mode, e.g.
  // malloc -> malloc_unified. Lets a runtime name its entry points otherwise.
  std::string unifiedHeapAllocSuffix = "_unified";
  std::string managedHeapAllocSuffix = "_managed";

  // Memory may be accessed through misaligned addresses, so loads and stores
  // must not assume the natural alignment of the accessed type. Set from the
  // module (see fir::getAssumeUnalignedAccess) when the pass runs.
  bool assumeUnalignedAccess = false;
};

/// Convert FIR to the LLVM IR dialect with default options.
std::unique_ptr<mlir::Pass> createFIRToLLVMPass();

/// Convert FIR to the LLVM IR dialect
std::unique_ptr<mlir::Pass> createFIRToLLVMPass(FIRToLLVMPassOptions options);

using LLVMIRLoweringPrinter =
    std::function<void(llvm::Module &, llvm::raw_ostream &)>;

/// Convert the LLVM IR dialect to LLVM-IR proper
std::unique_ptr<mlir::Pass> createLLVMDialectToLLVMPass(
    llvm::raw_ostream &output, LLVMIRLoweringPrinter printer =
                                   [](llvm::Module &m, llvm::raw_ostream &out) {
                                     m.renumberMetadataForAssembly();
                                     m.print(out, nullptr);
                                   });

/// Populate the given list with patterns that convert from FIR to LLVM.
/// With \p symbolTables, the patterns resolve symbols through the collection
/// instead of walking the module, and keep it current; the caller must have
/// built the tables with fir::buildSymbolTables (FIROpPatterns.h) before
/// applying the conversion.
void populateFIRToLLVMConversionPatterns(
    const fir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns,
    fir::FIRToLLVMPassOptions &options,
    mlir::SymbolTableCollection *symbolTables = nullptr);

/// Populate the pattern set with the PreCGRewrite patterns.
void populatePreCGRewritePatterns(mlir::RewritePatternSet &patterns,
                                  bool preserveDeclare);

} // namespace fir

// declarative passes
#define GEN_PASS_REGISTRATION
#include "flang/Optimizer/CodeGen/CGPasses.h.inc"

#endif // FORTRAN_OPTIMIZER_CODEGEN_CODEGEN_H
