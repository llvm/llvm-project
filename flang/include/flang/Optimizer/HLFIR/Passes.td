//===-- Passes.td - HLFIR pass definition file -------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_DIALECT_HLFIR_PASSES
#define FORTRAN_DIALECT_HLFIR_PASSES

include "mlir/Pass/PassBase.td"

class HLFIRPass<string passArg, string operation = "">
    : Pass<passArg, operation> {
  let cppNamespace = "::hlfir";
}

def ConvertHLFIRtoFIR : HLFIRPass<"convert-hlfir-to-fir", "::mlir::ModuleOp"> {
  let summary = "Lower High-Level FIR to FIR";
  let dependentDialects = [
    "mlir::func::FuncDialect",
    "mlir::DLTIDialect",
    "mlir::LLVM::LLVMDialect",
  ];
}

def BufferizeHLFIR : HLFIRPass<"bufferize-hlfir", "::mlir::ModuleOp"> {
  let summary = "Convert HLFIR operations operating on hlfir.expr into operations on memory";
  let options = [Option<"optimizeEmptyElementals", "opt-empty-elementals",
                        "bool", /*default=*/"false",
                        "When converting hlfir.elemental into a loop nest, "
                        "check if the resulting expression is an empty array, "
                        "and make sure none of the loops is executed.">];
}

def OptimizedBufferization : HLFIRPass<"opt-bufferization"> {
  let summary = "Special cases for hlfir.expr bufferization where we can avoid a temporary which would be created by the generic bufferization pass";
}

def LowerHLFIRIntrinsics : HLFIRPass<"lower-hlfir-intrinsics", "::mlir::ModuleOp"> {
  let summary = "Lower HLFIR transformational intrinsic operations";
  let description = [{
    Before lowering, hlfir.as_expr copies of scalar variables that are only
    read by operations also accepting variables (e.g. hlfir.index or the
    right-hand side of hlfir.assign) are removed when the variable cannot be
    modified or deallocated before these reads.
  }];
}

def LowerHLFIROrderedAssignments : HLFIRPass<"lower-hlfir-ordered-assignments", "::mlir::ModuleOp"> {
  let summary = "Lower HLFIR ordered assignments like forall and where operations";
  let options = [
    Option<"tryFusingAssignments", "fuse-assignments",
           "bool", /*default=*/"false",
           "Fuse Forall and Where assignments in the same loop nest when legal."
           "It is not clear yet if this is always beneficial. It may be best to"
           "leave this to later loop optimizations."
           "Hence this is off by default.">
  ];
}

def SimplifyHLFIRIntrinsics : HLFIRPass<"simplify-hlfir-intrinsics"> {
  let summary = "Simplify HLFIR intrinsic operations that don't need to result in runtime calls";
  let options = [Option<"allowNewSideEffects", "allow-new-side-effects", "bool",
                        /*default=*/"false",
                        "If enabled, then the HLFIR operations simplification "
                        "may introduce operations with side effects. "
                        "For example, hlfir.matmul may be inlined as "
                        "and hlfir.eval_in_mem with hlfir.assign inside it."
                        "The hlfir.assign has a write effect on the memory "
                        "argument of hlfir.eval_in_mem, which may block "
                        "some existing MLIR transformations (e.g. CSE) "
                        "that otherwise would have been possible across "
                        "the hlfir.matmul.">,
                 Option<"fpMaxminBehavior", "fp-maxmin-behavior",
                        "Fortran::common::FPMaxminBehavior",
                        /*default=*/"Fortran::common::FPMaxminBehavior::Legacy",
                        "This option defines the FP max/min behavior.",
                        [{::llvm::cl::values(
               clEnumValN(Fortran::common::FPMaxminBehavior::Legacy,
                          "legacy", "cmp+select"),
               clEnumValN(Fortran::common::FPMaxminBehavior::Portable,
                          "portable", "same as legacy, except that "
                          "arith.max/minnumf may be used when nnan "
                          "and nsz fast math flags are enabled"),
               clEnumValN(Fortran::common::FPMaxminBehavior::Extremum,
                          "extremum", "arith.max/minimumf"),
               clEnumValN(Fortran::common::FPMaxminBehavior::ExtremeNum,
                          "extremenum", "arith.max/minnumf"))}]>,
                 Option<"onlySum", "only-sum", "bool",
                        /*default=*/"false",
                        "Simplify only hlfir.sum operations">,
                 Option<"compensatedSum", "compensated-sum", "bool",
                        /*default=*/"false",
                        "Preserve runtime calls for real and complex SUM "
                        "that use compensated summation">];
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];
}

def ExpressionSimplification : HLFIRPass<"hlfir-expression-simplification"> {
  let summary = "Simplify Fortran expressions";
}

def InlineElementals : HLFIRPass<"inline-elementals"> {
  let summary = "Inline chained hlfir.elemental operations";
}

def SeparateAllocatableAssign : HLFIRPass<"separate-allocatable-assign"> {
  let summary = "Separate reallocation from allocatable array assignments";
  let description = [{
    Transform `hlfir.assign %rhs to %lhs realloc` into a conditional
    reallocation of the LHS followed by a non-realloc `hlfir.assign`.
    This separates host-side allocation from device-side computation
    for OpenACC/OpenMP offloading and runs at all optimization levels.
  }];
}

def InlineHLFIRAssign : HLFIRPass<"inline-hlfir-assign"> {
  let summary = "Inline hlfir.assign operations";
  let options = [Option<
                     "onlyScalarRHS", "only-scalar-rhs", "bool",
                     /*default=*/"false",
                     "Only inline assignments where RHS is a numeric or "
                     "logical scalar broadcast "
                     "to an array LHS, even when other array operations "
                     "are left to the runtime.">];
}

def InlineHLFIRCopy : HLFIRPass<"inline-hlfir-copy"> {
  let summary = "Inline hlfir.copy_in and hlfir.copy_out operations";
  let description = [{
    Replaces eligible `hlfir.copy_in` and `hlfir.copy_out` operations with an
    explicit temporary and element-wise copy. The temporary allocation uses the
    small-array threshold from the module's `fir.allocation_policy` attribute.
  }];
  let dependentDialects = [
    "fir::FIROpsDialect", "mlir::DLTIDialect", "mlir::LLVM::LLVMDialect",
    "mlir::arith::ArithDialect"
  ];
  // Normally taken from the fir.allocation_policy module attribute; this
  // option overrides it, and only when set explicitly.
  let options = [
    Option<"smallArrayThresholdBytes", "small-array-threshold", "uint64_t",
           /*default=*/"fir::AllocationPolicy::smallArrayThresholdBytesDefault",
           "When provided, override the small array threshold from the "
           "fir.allocation_policy module attribute. "
           "Copy-in buffers whose size is a compile-time constant of at most "
           "this many bytes are allocated on the stack. Bigger buffers, and "
           "buffers with a runtime size, are allocated on the heap.">
  ];
}

def PropagateFortranVariableAttributes : HLFIRPass<"propagate-fortran-attrs"> {
  let summary = "Propagate FortranVariableFlagsAttr attributes through HLFIR";
}

#endif //FORTRAN_DIALECT_HLFIR_PASSES
