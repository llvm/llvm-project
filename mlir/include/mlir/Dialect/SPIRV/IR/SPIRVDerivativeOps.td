//===-- SPIRVDerivativeOps.td - SPIR-V Derivative Ops ------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains derivative instructions for the SPIR-V dialect.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_SPIRV_IR_DERIVATIVE_OPS
#define MLIR_DIALECT_SPIRV_IR_DERIVATIVE_OPS

include "mlir/Dialect/SPIRV/IR/SPIRVBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Derivatives depend on other invocations in the derivative group and cannot
// be speculated across control flow.
class SPIRV_DerivativeOp<string mnemonic> :
    SPIRV_UnaryOp<mnemonic, SPIRV_Float32, SPIRV_Float32,
                  [NoMemoryEffect, SameOperandsAndResultType]> {
  let availability = [
    MinVersion<SPIRV_V_1_0>,
    MaxVersion<SPIRV_V_1_6>,
    Extension<[]>,
    Capability<[SPIRV_C_Shader]>
  ];
}

// -----

def SPIRV_DPdxOp : SPIRV_DerivativeOp<"DPdx"> {
  let summary = "Compute the partial derivative with respect to window x.";

  let description = [{
    The result is either the fine or the coarse x derivative of the operand,
    computed component-wise.

    #### Example:

    ```mlir
    %dx = spirv.DPdx %p : f32
    ```
  }];
}

// -----

def SPIRV_DPdyOp : SPIRV_DerivativeOp<"DPdy"> {
  let summary = "Compute the partial derivative with respect to window y.";

  let description = [{
    The result is either the fine or the coarse y derivative of the operand,
    computed component-wise.

    #### Example:

    ```mlir
    %dy = spirv.DPdy %p : vector<2xf32>
    ```
  }];
}

// -----

def SPIRV_FwidthOp : SPIRV_DerivativeOp<"Fwidth"> {
  let summary = "Sum the absolute values of the x and y derivatives.";

  let description = [{
    Each component of the result is the sum of the absolute values of the
    corresponding components of OpDPdx and OpDPdy applied to the operand.

    #### Example:

    ```mlir
    %width = spirv.Fwidth %p : f32
    ```
  }];
}

#endif // MLIR_DIALECT_SPIRV_IR_DERIVATIVE_OPS
