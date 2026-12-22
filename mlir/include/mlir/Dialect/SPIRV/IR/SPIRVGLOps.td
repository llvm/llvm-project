//===- SPIRVGLOps.td - GLSL extended insts spec file -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is the op definition spec of GLSL extension ops.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_SPIRV_IR_GL_OPS
#define MLIR_DIALECT_SPIRV_IR_GL_OPS

include "mlir/Dialect/SPIRV/IR/SPIRVBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// SPIR-V GLSL 4.50 opcode specification.
//===----------------------------------------------------------------------===//

// Base class for all OpenGL ops.
class SPIRV_GLOp<string mnemonic, int opcode, list<Trait> traits = []> :
  SPIRV_ExtInstOp<mnemonic, "GL", "GLSL.std.450", opcode, traits> {

  let availability = [
    MinVersion<SPIRV_V_1_0>,
    MaxVersion<SPIRV_V_1_6>,
    Extension<[]>,
    Capability<[SPIRV_C_Shader]>
  ];
}

// Base class for GL unary ops.
class SPIRV_GLUnaryOp<string mnemonic, int opcode, Type resultType,
                      Type operandType, list<Trait> traits = []> :
  SPIRV_GLOp<mnemonic, opcode, !listconcat([NoMemoryEffect], traits)> {

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<operandType>:$operand
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<resultType>:$result
  );

  let hasVerifier = 0;
}

// Base class for GL Unary arithmetic ops where return type matches
// the operand type.
class SPIRV_GLUnaryArithmeticOp<string mnemonic, int opcode, Type type,
                                list<Trait> traits = []> :
  SPIRV_GLUnaryOp<mnemonic, opcode, type, type,
                  traits # [SameOperandsAndResultType]> {
  let assemblyFormat = "$operand `:` type($operand) attr-dict";
}

// Base class for GL binary ops.
class SPIRV_GLBinaryOp<string mnemonic, int opcode, Type resultType,
                        Type operandType, list<Trait> traits = []> :
  SPIRV_GLOp<mnemonic, opcode, !listconcat([NoMemoryEffect], traits)> {

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<operandType>:$lhs,
    SPIRV_ScalarOrVectorOf<operandType>:$rhs
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<resultType>:$result
  );

  let hasVerifier = 0;
}

// Base class for GL Binary arithmetic ops where operand types and
// return type matches.
class SPIRV_GLBinaryArithmeticOp<string mnemonic, int opcode, Type type,
                                 list<Trait> traits = []> :
  SPIRV_GLBinaryOp<mnemonic, opcode, type, type,
                   traits # [SameOperandsAndResultType]> {
  let assemblyFormat = "operands attr-dict `:` type($result)";
}

// Base class for GL ternary ops.
class SPIRV_GLTernaryArithmeticOp<string mnemonic, int opcode, Type type,
                        list<Trait> traits = []> :
  SPIRV_GLOp<mnemonic, opcode, !listconcat([NoMemoryEffect], traits)> {

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<type>:$x,
    SPIRV_ScalarOrVectorOf<type>:$y,
    SPIRV_ScalarOrVectorOf<type>:$z
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<type>:$result
  );

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 0;
}

class SPIRV_GLSquareMatrixOf<Type type> :
  ConfinedType<SPIRV_MatrixOf<type>, [CPred<
      "::llvm::cast<::mlir::spirv::MatrixType>($_self).getNumColumns() == "
      "::llvm::cast<::mlir::spirv::MatrixType>($_self).getNumRows()">],
      "square " # SPIRV_MatrixOf<type>.summary>;

// -----

def SPIRV_GLFAbsOp : SPIRV_GLUnaryArithmeticOp<"FAbs", 4, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Absolute value of operand";

  let description = [{
    Result is x if x >= 0; otherwise result is -x.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.FAbs %0 : f32
    %3 = spirv.GL.FAbs %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLSAbsOp : SPIRV_GLUnaryArithmeticOp<"SAbs", 5, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Absolute value of operand";

  let description = [{
    Result is x if x ≥ 0; otherwise result is -x, where x is interpreted as a
    signed integer.

    Result Type and the type of x must both be integer scalar or integer vector
    types. Result Type and operand types must have the same number of components
    with the same component width. Results are computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.SAbs %0 : i32
    %3 = spirv.GL.SAbs %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_GLCeilOp : SPIRV_GLUnaryArithmeticOp<"Ceil", 9, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Rounds up to the next whole number";

  let description = [{
    Result is the value equal to the nearest whole number that is greater than
    or equal to x.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Ceil %0 : f32
    %3 = spirv.GL.Ceil %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLCosOp : SPIRV_GLUnaryArithmeticOp<"Cos", 14, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Cosine of operand in radians";

  let description = [{
    The standard trigonometric cosine of x radians.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Cos %0 : f32
    %3 = spirv.GL.Cos %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLSinOp : SPIRV_GLUnaryArithmeticOp<"Sin", 13, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Sine of operand in radians";

  let description = [{
    The standard trigonometric sine of x radians.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Sin %0 : f32
    %3 = spirv.GL.Sin %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLTanOp : SPIRV_GLUnaryArithmeticOp<"Tan", 15, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Tangent of operand in radians";

  let description = [{
    The standard trigonometric tangent of x radians.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Tan %0 : f32
    %3 = spirv.GL.Tan %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLAsinOp : SPIRV_GLUnaryArithmeticOp<"Asin", 16, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Arc Sine of operand in radians";

  let description = [{
    The standard trigonometric arc sine of x radians.

    Result is an angle, in radians, whose sine is x. The range of result values
    is [-π / 2, π / 2]. The resulting value is NaN if abs x > 1.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Asin %0 : f32
    %3 = spirv.GL.Asin %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLAcosOp : SPIRV_GLUnaryArithmeticOp<"Acos", 17, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Arc Cosine of operand in radians";

  let description = [{
    The standard trigonometric arc cosine of x radians.

    Result is an angle, in radians, whose cosine is x. The range of result
    values is [0, π]. The resulting value is NaN if abs x > 1.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Acos %0 : f32
    %3 = spirv.GL.Acos %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLAtanOp : SPIRV_GLUnaryArithmeticOp<"Atan", 18, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Arc Tangent of operand in radians";

  let description = [{
    The standard trigonometric arc tangent of x radians.

    Result is an angle, in radians, whose tangent is y_over_x. The range of
    result values is [-π / 2, π / 2].

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Atan %0 : f32
    %3 = spirv.GL.Atan %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLExpOp : SPIRV_GLUnaryArithmeticOp<"Exp", 27, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Exponentiation of Operand 1";

  let description = [{
    Result is the natural exponentiation of x; e^x.

    The operand x must be a scalar or vector whose component type is
    16-bit or 32-bit floating-point.

    Result Type and the type of x must be the same type. Results are
    computed per component.";

    #### Example:

    ```mlir
    %2 = spirv.GL.Exp %0 : f32
    %3 = spirv.GL.Exp %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLFloorOp : SPIRV_GLUnaryArithmeticOp<"Floor", 8, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Rounds down to the next whole number";

  let description = [{
    Result is the value equal to the nearest whole number that is less than or
    equal to x.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Floor %0 : f32
    %3 = spirv.GL.Floor %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLRoundOp: SPIRV_GLUnaryArithmeticOp<"Round", 1, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Rounds to the nearest whole number";

  let description = [{
    Result is the value equal to the nearest whole number to x. The fraction
    0.5 will round in a direction chosen by the implementation, presumably
    the direction that is fastest. This includes the possibility that
    Round x is the same value as RoundEven x for all values of x.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Round %0 : f32
    %3 = spirv.GL.Round %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLRoundEvenOp: SPIRV_GLUnaryArithmeticOp<"RoundEven", 2, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Rounds to the nearest even whole number";

  let description = [{
    Result is the value equal to the nearest whole number to x. A fractional
    part of 0.5 will round toward the nearest even whole number. (Both 3.5 and
    4.5 for x will be 4.0.)

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.RoundEven %0 : f32
    %3 = spirv.GL.RoundEven %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLTruncOp: SPIRV_GLUnaryArithmeticOp<"Trunc", 3, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Rounds to the nearest whole number toward zero";

  let description = [{
    Result is the value equal to the nearest whole number to x whose absolute
    value is not larger than the absolute value of x.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Trunc %0 : f32
    %3 = spirv.GL.Trunc %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLInverseSqrtOp : SPIRV_GLUnaryArithmeticOp<"InverseSqrt", 32, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Reciprocal of sqrt(operand)";

  let description = [{
    Result is the reciprocal of sqrt x. The resulting value is NaN if x < 0.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.InverseSqrt %0 : f32
    %3 = spirv.GL.InverseSqrt %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLLogOp : SPIRV_GLUnaryArithmeticOp<"Log", 28, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Natural logarithm of the operand";

  let description = [{
    Result is the natural logarithm of x, i.e., the value y which satisfies the
    equation x = ey. The resulting value is NaN if x < 0.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Log %0 : f32
    %3 = spirv.GL.Log %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLMatrixInverseOp : SPIRV_GLOp<"MatrixInverse", 34,
    [Pure, SameOperandsAndResultType]> {
  let summary = "Compute the inverse of a matrix";

  let description = [{
    Result is the inverse of the operand. The operand x must be a square matrix
    of floating-point type.

    Result Type and the type of x must be the same type.

    #### Example:

    ```mlir
    %0 = spirv.GL.MatrixInverse %matrix : !spirv.matrix<4 x vector<4xf32>>
    ```
  }];

  let arguments = (ins
    SPIRV_GLSquareMatrixOf<SPIRV_Float>:$matrix
  );

  let results = (outs
    SPIRV_GLSquareMatrixOf<SPIRV_Float>:$result
  );

  let assemblyFormat = "$matrix attr-dict `:` type($matrix)";

  let hasVerifier = 0;
}

// -----

def SPIRV_GLFMaxOp : SPIRV_GLBinaryArithmeticOp<"FMax", 40, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return maximum of two floating-point operands";

  let description = [{
    Result is y if x < y; otherwise result is x. Which operand is the result
    if one of the operands is a NaN is implementation-dependent.

    The operands must all be a scalar or vector whose component type
    is floating-point.

    Result Type and the type of all operands must be the same
    type. Results are computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.FMax %0, %1 : f32
    %3 = spirv.GL.FMax %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLUMaxOp : SPIRV_GLBinaryArithmeticOp<"UMax", 41, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return maximum of two unsigned integer operands";

  let description = [{
    Result is y if x < y; otherwise result is x, where x and y are interpreted
    as unsigned integers.

    Result Type and the type of x and y must both be integer scalar or integer
    vector types. Result Type and operand types must have the same number of
    components with the same component width. Results are computed per
    component.

    #### Example:

    ```mlir
    %2 = spirv.GL.UMax %0, %1 : i32
    %3 = spirv.GL.UMax %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_GLSMaxOp : SPIRV_GLBinaryArithmeticOp<"SMax", 42, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return maximum of two signed integer operands";

  let description = [{
    Result is y if x < y; otherwise result is x, where x and y are interpreted
    as signed integers.

    Result Type and the type of x and y must both be integer scalar or integer
    vector types. Result Type and operand types must have the same number of
    components with the same component width. Results are computed per
    component.

    #### Example:

    ```mlir
    %2 = spirv.GL.SMax %0, %1 : i32
    %3 = spirv.GL.SMax %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_GLFMinOp : SPIRV_GLBinaryArithmeticOp<"FMin", 37, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return minimum of two floating-point operands";

  let description = [{
    Result is y if y < x; otherwise result is x. Which operand is the result
    if one of the operands is a NaN is implementation-dependent.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results are
    computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.FMin %0, %1 : f32
    %3 = spirv.GL.FMin %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLUMinOp : SPIRV_GLBinaryArithmeticOp<"UMin", 38, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return minimum of two unsigned integer operands";

  let description = [{
    Result is y if y < x; otherwise result is x, where x and y are interpreted
    as unsigned integers.

    Result Type and the type of x and y must both be integer scalar or integer
    vector types. Result Type and operand types must have the same number of
    components with the same component width. Results are computed per
    component.

    #### Example:

    ```mlir
    %2 = spirv.GL.UMin %0, %1 : i32
    %3 = spirv.GL.UMin %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_GLSMinOp : SPIRV_GLBinaryArithmeticOp<"SMin", 39, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return minimum of two signed integer operands";

  let description = [{
    Result is y if y < x; otherwise result is x, where x and y are interpreted
    as signed integers.

    Result Type and the type of x and y must both be integer scalar or integer
    vector types. Result Type and operand types must have the same number of
    components with the same component width. Results are computed per
    component.

    #### Example:

    ```mlir
    %2 = spirv.GL.SMin %0, %1 : i32
    %3 = spirv.GL.SMin %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_GLPowOp : SPIRV_GLBinaryArithmeticOp<"Pow", 26, SPIRV_Float16or32> {
  let summary = "Return x raised to the y power of two operands";

  let description = [{
    Result is x raised to the y power; x^y.

    The resulting value is poison if x < 0. Result is poison if x = 0 and y ≤ 0.

    The operand x and y must be a scalar or vector whose component type is
    16-bit or 32-bit floating-point.

    Result Type and the type of all operands must be the same type. Results are
    computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Pow %0, %1 : f32
    %3 = spirv.GL.Pow %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLFSignOp : SPIRV_GLUnaryArithmeticOp<"FSign", 6, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Returns the sign of the operand";

  let description = [{
    Result is 1.0 if x > 0, 0.0 if x = 0, or -1.0 if x < 0.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.FSign %0 : f32
    %3 = spirv.GL.FSign %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLSSignOp : SPIRV_GLUnaryArithmeticOp<"SSign", 7, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Returns the sign of the operand";

  let description = [{
    Result is 1 if x > 0, 0 if x = 0, or -1 if x < 0, where x is interpreted as
    a signed integer.

    Result Type and the type of x must both be integer scalar or integer vector
    types. Result Type and operand types must have the same number of components
    with the same component width. Results are computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.SSign %0 : i32
    %3 = spirv.GL.SSign %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_GLSqrtOp : SPIRV_GLUnaryArithmeticOp<"Sqrt", 31, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Returns the square root of the operand";

  let description = [{
    Result is the square root of x. The resulting value is NaN if x < 0.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Sqrt %0 : f32
    %3 = spirv.GL.Sqrt %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLSinhOp : SPIRV_GLUnaryArithmeticOp<"Sinh", 19, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Hyperbolic sine of operand in radians";

  let description = [{
    Hyperbolic sine of x radians.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Sinh %0 : f32
    %3 = spirv.GL.Sinh %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLCoshOp : SPIRV_GLUnaryArithmeticOp<"Cosh", 20, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Hyperbolic cosine of operand in radians";

  let description = [{
    Hyperbolic cosine of x radians.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Cosh %0 : f32
    %3 = spirv.GL.Cosh %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLTanhOp : SPIRV_GLUnaryArithmeticOp<"Tanh", 21, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Hyperbolic tangent of operand in radians";

  let description = [{
    Hyperbolic tangent of x radians.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Tanh %0 : f32
    %3 = spirv.GL.Tanh %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLAsinhOp : SPIRV_GLUnaryArithmeticOp<"Asinh", 22, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Arc hyperbolic sine of operand in radians.";

  let description = [{
    Arc hyperbolic sine; result is the inverse of sinh.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Asinh %0 : f32
    %3 = spirv.GL.Asinh %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLAcoshOp : SPIRV_GLUnaryArithmeticOp<"Acosh", 23, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Arc hyperbolic cosine of operand in radians.";

  let description = [{
    Arc hyperbolic cosine; result is the non-negative inverse of cosh. The resulting
    value is NaN if x < 1.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Acosh %0 : f32
    %3 = spirv.GL.Acosh %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLAtanhOp : SPIRV_GLUnaryArithmeticOp<"Atanh", 24, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Arc hyperbolic tangent of operand in radians.";

  let description = [{
    Arc hyperbolic tangent; result is the inverse of tanh. The resulting value
    is NaN if abs x ≥ 1.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Atanh %0 : f32
    %3 = spirv.GL.Atanh %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLAtan2Op : SPIRV_GLBinaryArithmeticOp<"Atan2", 25, SPIRV_Float16or32> {
  let summary = "Arc tangent of y / x in radians";

  let description = [{
    Result is the arc tangent of y / x. The signs of x and y are used to
    determine what quadrant the angle is in. The range of result values is
    [-π, π]. Result is poison if x and y are both 0.

    The operand y and x must be a scalar or vector whose component type is
    16-bit or 32-bit floating-point.

    Result Type and the type of all operands must be the same type. Results are
    computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Atan2 %0, %1 : f32
    %3 = spirv.GL.Atan2 %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLRadiansOp : SPIRV_GLUnaryArithmeticOp<"Radians", 11, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Convert a quantity in degrees to radians";

  let description = [{
    Result is the quantity in radians for the quantity x given in degrees, i.e.,
    (π / 180) * x.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Radians %0 : f32
    %3 = spirv.GL.Radians %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLDegreesOp : SPIRV_GLUnaryArithmeticOp<"Degrees", 12, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Convert a quantity in radians to degrees";

  let description = [{
    Result is the quantity in degrees for the quantity x given in radians, i.e.,
    (180 / π) * x.

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Degrees %0 : f32
    %3 = spirv.GL.Degrees %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLExp2Op : SPIRV_GLUnaryArithmeticOp<"Exp2", 29, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Result is 2 raised to the x power";

  let description = [{
    Result is 2 raised to the x power; 2**x.

    ```
    exp2(Inf) = Inf.
    exp2(-Inf) = +0.
    ```

    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Exp2 %0 : f32
    %3 = spirv.GL.Exp2 %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLLog2Op : SPIRV_GLUnaryArithmeticOp<"Log2", 30, SPIRV_Float16or32, [AlwaysSpeculatable]> {
  let summary = "Result is the base-2 logarithm of x";

  let description = [{
    Result is the base-2 logarithm of x, i.e., the value y which satisfies the
    equation x = 2**y. The resulting value is NaN if x < 0. Moreover:

    ```
    log(Inf) = Inf
    log(1.0) = +0
    log(±0) = -Inf
    ```
    
    The operand x must be a scalar or vector whose component type is 16-bit or
    32-bit floating-point.

    Result Type and the type of x must be the same type. Results are computed
    per component.

    #### Example:
    
    ```mlir
    %2 = spirv.GL.Log2 %0 : f32
    %3 = spirv.GL.Log2 %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLFClampOp : SPIRV_GLTernaryArithmeticOp<"FClamp", 43, SPIRV_Float> {
  let summary = "Clamp x between min and max values.";

  let description = [{
    Result is min(max(x, minVal), maxVal). The resulting value is poison if
    minVal > maxVal. The semantics used by min() and max() are those of FMin and
    FMax.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results are
    computed per component.

    <!-- End of AutoGen section -->
    ```
    fclamp-op ::= ssa-id `=` `spirv.GL.FClamp` ssa-use, ssa-use, ssa-use `:`
               float-scalar-vector-type
    ```
    #### Example:

    ```mlir
    %2 = spirv.GL.FClamp %x, %min, %max : f32
    %3 = spirv.GL.FClamp %x, %min, %max : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLUClampOp : SPIRV_GLTernaryArithmeticOp<"UClamp", 44, SPIRV_Integer> {
  let summary = "Clamp x between min and max values.";

  let description = [{
    Result is min(max(x, minVal), maxVal), where x, minVal and maxVal are
    interpreted as unsigned integers. The resulting value is poison if
    minVal > maxVal.

    Result Type and the type of the operands must both be integer scalar or
    integer vector types. Result Type and operand types must have the same number
    of components with the same component width. Results are computed per
    component.

    <!-- End of AutoGen section -->
    ```
    uclamp-op ::= ssa-id `=` `spirv.GL.UClamp` ssa-use, ssa-use, ssa-use `:`
               unsigned-signless-scalar-vector-type
    ```
    #### Example:

    ```mlir
    %2 = spirv.GL.UClamp %x, %min, %max : i32
    %3 = spirv.GL.UClamp %x, %min, %max : vector<3xui16>
    ```
  }];
}

// -----

def SPIRV_GLSClampOp : SPIRV_GLTernaryArithmeticOp<"SClamp", 45, SPIRV_Integer> {
  let summary = "Clamp x between min and max values.";

  let description = [{
    Result is min(max(x, minVal), maxVal), where x, minVal and maxVal are
    interpreted as signed integers. The resulting value is poison if
    minVal > maxVal.

    Result Type and the type of the operands must both be integer scalar or
    integer vector types. Result Type and operand types must have the same number
    of components with the same component width. Results are computed per
    component.

    <!-- End of AutoGen section -->
    ```
    uclamp-op ::= ssa-id `=` `spirv.GL.UClamp` ssa-use, ssa-use, ssa-use `:`
               sgined-scalar-vector-type
    ```
    #### Example:

    ```mlir
    %2 = spirv.GL.SClamp %x, %min, %max : si32
    %3 = spirv.GL.SClamp %x, %min, %max : vector<3xsi16>
    ```
  }];
}

// -----

def SPIRV_GLNMaxOp : SPIRV_GLBinaryArithmeticOp<"NMax", 80, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return maximum of two floating-point operands, NaN-aware";

  let description = [{
    Result is y if x < y; otherwise result is x, where x and y are interpreted
    as floating-point. NMax considers a NaN argument as missing, so if one
    operand is a NaN the result is the other operand. If both operands are NaNs,
    the result is a NaN.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results are
    computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.NMax %0, %1 : f32
    %3 = spirv.GL.NMax %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLNMinOp : SPIRV_GLBinaryArithmeticOp<"NMin", 79, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return minimum of two floating-point operands, NaN-aware";

  let description = [{
    Result is y if y < x; otherwise result is x, where x and y are interpreted
    as floating-point. NMin considers a NaN argument as missing, so if one
    operand is a NaN the result is the other operand. If both operands are NaNs,
    the result is a NaN.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results are
    computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.NMin %0, %1 : f32
    %3 = spirv.GL.NMin %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLNClampOp : SPIRV_GLTernaryArithmeticOp<"NClamp", 81, SPIRV_Float> {
  let summary = "Clamp x between min and max values, NaN-aware";

  let description = [{
    Result is min(max(x, minVal), maxVal). The resulting value is poison if
    minVal > maxVal. The semantics used by min() and max() are those of NMin
    and NMax, so NaN arguments are considered missing.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results are
    computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.NClamp %x, %min, %max : f32
    %3 = spirv.GL.NClamp %x, %min, %max : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLFmaOp : SPIRV_GLTernaryArithmeticOp<"Fma", 50, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Computes a * b + c.";

  let description = [{
    In uses where this operation is decorated with NoContraction:

    - fma is considered a single operation, whereas the expression a * b + c
      is considered two operations.
    - The precision of fma can differ from the precision of the expression
      a * b + c.
    - fma will be computed with the same precision as any other fma decorated
      with NoContraction, giving invariant results for the same input values
      of a, b, and c.

    Otherwise, in the absence of a NoContraction decoration, there are no
    special constraints on the number of operations or difference in precision
    between fma and the expression a * b +c.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results
    are computed per component.

    <!-- End of AutoGen section -->
    ```
    fma-op ::= ssa-id `=` `spirv.GL.Fma` ssa-use, ssa-use, ssa-use `:`
               float-scalar-vector-type
    ```
    #### Example:

    ```mlir
    %0 = spirv.GL.Fma %a, %b, %c : f32
    %1 = spirv.GL.Fma %a, %b, %c : vector<3xf16>
    ```
  }];
}

// ----

def SPIRV_GLFrexpStructOp : SPIRV_GLOp<"FrexpStruct", 52, [NoMemoryEffect]> {
  let summary = "Splits x into two components such that x = significand * 2^exponent";

  let description = [{
    Result is a structure containing x split into a floating-point significand
    in the range (-1.0, 0.5] or [0.5, 1.0) and an integral exponent of 2, such that:

    x = significand * 2^exponent

    If x is a zero, the exponent is 0.0. If x is an infinity or a NaN, the
    exponent is poison. If x is 0.0, the significand is 0.0. If x is -0.0,
    the significand is -0.0

    Result Type must be an OpTypeStruct with two members. Member 0 must have
    the same type as the type of x. Member 0 holds the significand. Member 1
    must be a scalar or vector with integer component type, with 32-bit
    component width. Member 1 holds the exponent. These two members and x must
    have the same number of components.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    #### Example:

    ```mlir
    %2 = spirv.GL.FrexpStruct %0 : f32 -> !spirv.struct<f32, i32>
    %3 = spirv.GL.FrexpStruct %0 : vector<3xf32> -> !spirv.struct<vector<3xf32>, vector<3xi32>>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$operand
  );

  let results = (outs
    SPIRV_AnyStruct:$result
  );

  let assemblyFormat = [{
    attr-dict $operand `:` type($operand) `->` type($result)
  }];
}

def SPIRV_GLLdexpOp :
  SPIRV_GLOp<"Ldexp", 53, [
      NoMemoryEffect, AllTypesMatch<["x", "y"]>]> {
  let summary = "Builds y such that y = significand * 2^exponent";

  let description = [{
    Builds a floating-point number from x and the corresponding
    integral exponent of two in exp:

    significand * 2^exponent

    If this product is too large to be finitely represented in the floating-point
    type, the resulting value is poison. If exp is greater than +128 (single
    precision), +1024 (double precision) or +16 (half precision), the resulting
    value is poison. If exp is less than -126 (single precision) or -1022 (double
    precision), the result may be flushed to zero. Additionally, splitting the
    value into a significand and exponent using frexp and then reconstructing a
    floating-point value using ldexp should yield the original input for zero and
    all finite non-denormalized values.

    The operand x must be a scalar or vector whose component type is floating-point.

    The exp operand must be a scalar or vector with integer component type.
    The number of components in x and exp must be the same.

    Result Type must be the same type as the type of x. Results are computed per
    component.

    <!-- End of AutoGen section -->

    #### Example:

    ```mlir
    %y = spirv.GL.Ldexp %x : f32, %exp : i32 -> f32
    %y = spirv.GL.Ldexp %x : vector<3xf32>, %exp : vector<3xi32> -> vector<3xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x,
    SPIRV_ScalarOrVectorOf<SPIRV_Integer>:$exp
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$y
  );

  let assemblyFormat = [{
    attr-dict $x `:` type($x) `,` $exp `:` type($exp) `->` type($y)
  }];
}

def SPIRV_GLFMixOp :
  SPIRV_GLOp<"FMix", 46, [
      Pure, AllTypesMatch<["x", "y", "a", "result"]>]> {
  let summary = "Builds the linear blend of x and y";

  let description = [{
    Result is the linear blend of x and y, i.e., x * (1 - a) + y * a.

    The operands must all be a scalar or vector whose component type is floating-point.

    Result Type and the type of all operands must be the same type. Results are computed per component.

    <!-- End of AutoGen section -->

    #### Example:

    ```mlir
    %0 = spirv.GL.FMix %x : f32, %y : f32, %a : f32 -> f32
    %0 = spirv.GL.FMix %x : vector<4xf32>, %y : vector<4xf32>, %a : vector<4xf32> -> vector<4xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x,
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$y,
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$a
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$result
  );

  let assemblyFormat = [{
    attr-dict $x `:` type($x) `,` $y `:` type($y) `,` $a `:` type($a) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_GLLengthOp : SPIRV_GLOp<"Length", 66, [
    Pure,
    TypesMatchWith<"result type must match operand element type",
                  "operand", "result",
                  "::mlir::getElementTypeOrSelf($_self)">
  ]> {
  let summary = "Return the length of a vector x";

  let description = [{
    Result is the length of vector x, i.e., sqrt(x[0]**2 + x[1]**2 + ...).

    The operand x must be a scalar or vector whose component type is floating-point.

    Result Type must be a scalar of the same type as the component type of x.

    #### Example:

    ```mlir
    %2 = spirv.GL.Length %0 : vector<3xf32> -> f32
    %3 = spirv.GL.Length %1 : f32 -> f32
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$operand
  );

  let results = (outs
    SPIRV_Float:$result
  );

  let assemblyFormat = [{
    $operand attr-dict `:` type($operand) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_GLDistanceOp : SPIRV_GLOp<"Distance", 67, [
    Pure,
    AllTypesMatch<["p0", "p1"]>,
    TypesMatchWith<"result type must match operand element type",
                  "p0", "result",
                  "::mlir::getElementTypeOrSelf($_self)">
  ]> {
  let summary = "Return distance between two points";

  let description = [{
    Result is the distance between p0 and p1, i.e., length(p0 - p1).

    The operands must all be a scalar or vector whose component type is floating-point.

    Result Type must be a scalar of the same type as the component type of the operands.

    #### Example:

    ```mlir
    %2 = spirv.GL.Distance %0, %1 : vector<3xf32>, vector<3xf32> -> f32
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$p0,
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$p1
  );

  let results = (outs
    SPIRV_Float:$result
  );

  let assemblyFormat = [{
    operands attr-dict `:` type($p0) `,` type($p1) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_GLCrossOp : SPIRV_GLBinaryArithmeticOp<"Cross", 68, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return the cross product of two 3-component vectors";

  let description = [{
    Result is the cross product of x and y, i.e., the resulting components are, in order:

    x[1] * y[2] - y[1] * x[2]

    x[2] * y[0] - y[2] * x[0]

    x[0] * y[1] - y[0] * x[1]

    All the operands must be vectors of 3 components of a floating-point type.

    Result Type and the type of all operands must be the same type.

    #### Example:

    ```mlir
    %2 = spirv.GL.Cross %0, %1 : vector<3xf32>
    %3 = spirv.GL.Cross %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLNormalizeOp : SPIRV_GLUnaryArithmeticOp<"Normalize", 69, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Normalizes a vector operand";

  let description = [{
    Result is the vector in the same direction as x but with a length of 1.

    The operand x must be a scalar or vector whose component type is floating-point.

    Result Type and the type of x must be the same type.

    #### Example:

    ```mlir
    %2 = spirv.GL.Normalize %0 : vector<3xf32>
    %3 = spirv.GL.Normalize %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_GLReflectOp : SPIRV_GLBinaryArithmeticOp<"Reflect", 71, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Calculate reflection direction vector";

  let description = [{
    For the incident vector I and surface orientation N, the result is the reflection direction:

    I - 2 * dot(N, I) * N

    N must already be normalized in order to achieve the desired result.

    The operands must all be a scalar or vector whose component type is floating-point.

    Result Type and the type of all operands must be the same type.

    #### Example:

    ```mlir
    %2 = spirv.GL.Reflect %0, %1 : f32
    %3 = spirv.GL.Reflect %0, %1 : vector<3xf32>
    ```
  }];
}

// -----

def SPIRV_GLRefractOp : SPIRV_GLOp<"Refract", 72, [
    Pure,
    AllTypesMatch<["i", "n", "result"]>
  ]> {
  let summary = "Calculate refraction direction vector";

  let description = [{
    For the incident vector I, surface normal N, and ratio of indices of
    refraction eta, let k = 1.0 - eta * eta * (1.0 - dot(N, I) * dot(N, I)).
    Result is 0.0 if k < 0.0, else eta * I - (eta * dot(N, I) + sqrt(k)) * N.

    I and N must already be normalized in order to achieve the desired result.

    I and N must be a scalar or vector whose component type is floating-point.
    eta must be a floating-point scalar.

    Result Type and the types of I and N must be the same type.

    #### Example:

    ```mlir
    %0 = spirv.GL.Refract %i, %n, %eta : f32, f32, f32 -> f32
    %1 = spirv.GL.Refract %i, %n, %eta : vector<3xf32>, vector<3xf32>, f32 -> vector<3xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$i,
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$n,
    SPIRV_Float:$eta
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$result
  );

  let assemblyFormat = [{
    operands attr-dict `:` type($i) `,` type($n) `,` type($eta) `->` type($result)
  }];

  let hasVerifier = 0;
}

// ----

def SPIRV_GLStepOp : SPIRV_GLBinaryArithmeticOp<"Step", 48, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return 0.0 if x < edge, else 1.0";

  let description = [{
    Result is 0.0 if x < edge; otherwise result is 1.0.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results
    are computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.Step %edge, %x : f32
    %3 = spirv.GL.Step %edge, %x : vector<3xf32>
    ```
  }];
}

// ----

def SPIRV_GLSmoothStepOp : SPIRV_GLTernaryArithmeticOp<"SmoothStep", 49, SPIRV_Float> {
  let summary = "Return smooth Hermite interpolation between 0 and 1";

  let description = [{
    Result is 0.0 if x <= edge0 and 1.0 if x >= edge1 and performs smooth
    Hermite interpolation between 0 and 1 when edge0 < x < edge1. This is
    equivalent to:
      t = clamp((x - edge0) / (edge1 - edge0), 0, 1)
      t * t * (3 - 2 * t)

    The resulting value is undefined if edge0 >= edge1.

    The operands must all be a scalar or vector whose component type is
    floating-point.

    Result Type and the type of all operands must be the same type. Results
    are computed per component.

    #### Example:

    ```mlir
    %2 = spirv.GL.SmoothStep %edge0, %edge1, %x : f32
    %3 = spirv.GL.SmoothStep %edge0, %edge1, %x : vector<3xf32>
    ```
  }];
}

// ----

def SPIRV_GLFindILsbOp : SPIRV_GLUnaryArithmeticOp<"FindILsb", 73, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Integer least-significant bit";

  let description = [{
    Results in the bit number of the least-significant 1-bit in the binary
    representation of Value. If Value is 0, the result is -1.

    Result Type and the type of Value must both be integer scalar or
    integer vector types. Result Type and operand types must have the
    same number of components with the same component width. Results are
    computed per component.
  }];
}

// ----

def SPIRV_GLFindSMsbOp : SPIRV_GLUnaryArithmeticOp<"FindSMsb", 74, SPIRV_Int32, [AlwaysSpeculatable]> {
  let summary = "Signed-integer most-significant bit, with Value interpreted as a signed integer";

  let description = [{
    For positive numbers, the result will be the bit number of the most significant
    1-bit. For negative numbers, the result will be the bit number of the most
    significant 0-bit. For a Value of 0 or -1, the result is -1.

    Result Type and the type of Value must both be integer scalar or
    integer vector types. Result Type and operand types must have the
    same number of components with the same component width. Results are
    computed per component.

    This instruction is currently limited to 32-bit width components.
  }];
}

// ----

def SPIRV_GLFindUMsbOp : SPIRV_GLUnaryArithmeticOp<"FindUMsb", 75, SPIRV_Int32, [AlwaysSpeculatable]> {
  let summary = "Unsigned-integer most-significant bit";

  let description = [{
    Results in the bit number of the most-significant 1-bit in the binary
    representation of Value. If Value is 0, the result is -1.

    Result Type and the type of Value must both be integer scalar or
    integer vector types. Result Type and operand types must have the
    same number of components with the same component width. Results are
    computed per component.

    This instruction is currently limited to 32-bit width components.
  }];
}

// ----

def SPIRV_GLFractOp : SPIRV_GLUnaryArithmeticOp<"Fract", 10, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Returns the `x - floor(x)` of the operand";

  let description = [{
    Result is:

    ```
    fract(x) = x - floor(x)
    fract(±0) = +0
    fract(±Inf) = NaN
    ```

    The operand x must be a scalar or vector whose component type is floating-point.

    Result Type and the type of x must be the same type. Results are computed per component.

    #### Example:

    ```mlir
    %result = spirv.GL.Sqrt %x : f32
    %result = spirv.GL.Sqrt %x : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_GLPackHalf2x16Op : SPIRV_GLOp<"PackHalf2x16", 58, [Pure]> {
  let summary = "Pack two-component vector of 32-bit floats into a 32-bit integer";

  let description = [{
    Result is the unsigned integer obtained by converting the components of a
    two-component floating-point vector to the 16-bit OpTypeFloat, and then packing
    these two 16-bit integers into a 32-bit unsigned integer. The first vector
    component specifies the 16 least-significant bits of the result; the second
    component specifies the 16 most-significant bits.

    The RelaxedPrecision Decoration only affects the conversion step of the instruction.

    The v operand must be a vector of 2 components whose type is a 32-bit floating-point.

    Result Type must be a 32-bit integer type.

    #### Example:

    ```mlir
    %1 = spirv.GL.PackHalf2x16 %0 : vector<2xf32> -> i32
    ```
  }];

  let arguments = (ins
    VectorOfLengthAndType<[2], [SPIRV_Float32]>:$operand
  );

  let results = (outs
    SPIRV_Int32:$result
  );

  let assemblyFormat = [{
    attr-dict $operand `:` type($operand) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_GLUnpackHalf2x16Op : SPIRV_GLOp<"UnpackHalf2x16", 62, [Pure]> {
  let summary = "Unpack 32-bit integer into two-component vector of 32-bit floats";

  let description = [{
    Result is the two-component floating-point vector with components obtained by
    unpacking a 32-bit unsigned integer into a pair of 16-bit values, interpreting
    those values as 16-bit floating-point numbers according to the OpenGL
    Specification, and converting them to 32-bit floating-point values. Subnormal
    numbers are either preserved or flushed to zero, consistently within an
    implementation.

    The first component of the vector is obtained from the 16 least-significant bits
    of v; the second component is obtained from the 16 most-significant bits of v.

    The RelaxedPrecision Decoration only affects the conversion step of the instruction.

    The v operand must be a scalar with 32-bit integer type.

    Result Type must be a vector of 2 components whose type is 32-bit floating point.

    #### Example:

    ```mlir
    %1 = spirv.GL.UnpackHalf2x16 %0 : i32 -> vector<2xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_Int32:$operand
  );

  let results = (outs
    VectorOfLengthAndType<[2], [SPIRV_Float32]>:$result
  );

  let assemblyFormat = [{
    attr-dict $operand `:` type($operand) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_GLPackSnorm4x8Op : SPIRV_GLOp<"PackSnorm4x8", 54, [Pure]> {
  let summary = "Pack four-component vector of normalized 32-bit floats into a 32-bit integer";

  let description = [{
    First, converts each component of the normalized floating-point value v into
    8-bit integer values. These are then packed into the result.

    The conversion for component c of v to fixed point is done as follows:

    ```
    round(clamp(c, -1, +1) * 127.0)
    ```

    The RelaxedPrecision Decoration only affects the conversion step of the instruction.

    The first component of the vector is written to the least significant bits of the
    output; the last component is written to the most significant bits.

    The v operand must be a vector of 4 components whose type is a 32-bit floating-point.

    Result Type must be a 32-bit integer type.

    #### Example:

    ```mlir
    %0 = spirv.GL.PackSnorm4x8 %1 : vector<4xf32> -> i32
    ```
  }];

  let arguments = (ins
    VectorOfLengthAndType<[4], [SPIRV_Float32]>:$operand
  );

  let results = (outs
    SPIRV_Int32:$result
  );

  let assemblyFormat = [{
    attr-dict $operand `:` type($operand) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_GLPackUnorm4x8Op : SPIRV_GLOp<"PackUnorm4x8", 55, [Pure]> {
  let summary = "Pack four-component vector of normalized 32-bit floats into a 32-bit integer";

  let description = [{
    First, converts each component of the normalized floating-point value v into
    8-bit integer values. These are then packed into the result.

    The conversion for component c of v to fixed point is done as follows:

    ```
    round(clamp(c, 0, 1) * 255.0)
    ```

    The RelaxedPrecision Decoration only affects the conversion step of the instruction.

    The first component of the vector is written to the least significant bits of the
    output; the last component is written to the most significant bits.

    The v operand must be a vector of 4 components whose type is a 32-bit floating-point.

    Result Type must be a 32-bit integer type.

    #### Example:

    ```mlir
    %0 = spirv.GL.PackUnorm4x8 %1 : vector<4xf32> -> i32
    ```
  }];

  let arguments = (ins
    VectorOfLengthAndType<[4], [SPIRV_Float32]>:$operand
  );

  let results = (outs
    SPIRV_Int32:$result
  );

  let assemblyFormat = [{
    attr-dict $operand `:` type($operand) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_GLUnpackSnorm4x8Op : SPIRV_GLOp<"UnpackSnorm4x8", 63, [Pure]> {
  let summary = "Unpack 32-bit integer into four-component vector of normalized 32-bit floats";

  let description = [{
    First, unpacks a single 32-bit unsigned integer p into four 8-bit signed integers.
    Then, each component is converted to a normalized floating-point value to generate
    the result. The conversion for unpacked fixed-point value f to floating point is
    done as follows:

    ```
    clamp(f / 127.0, -1, +1)
    ```

    The first component of the result is extracted from the least significant bits of the
    input; the last component is extracted from the most significant bits.

    The RelaxedPrecision Decoration only affects the conversion step of the instruction.

    The p operand must be a scalar with 32-bit integer type.

    Result Type must be a vector of 4 components whose type is 32-bit floating point.

    #### Example:

    ```mlir
    %0 = spirv.GL.UnpackSnorm4x8 %1 : i32 -> vector<4xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_Int32:$operand
  );

  let results = (outs
    VectorOfLengthAndType<[4], [SPIRV_Float32]>:$result
  );

  let assemblyFormat = [{
    attr-dict $operand `:` type($operand) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

class SPIRV_GLUnpackUnormOp<string mnemonic, int opcode, int count> :
    SPIRV_GLOp<mnemonic, opcode, [Pure]> {
  let arguments = (ins SPIRV_Int32:$operand);
  let results = (outs VectorOfLengthAndType<[count], [SPIRV_Float32]>:$result);
  let assemblyFormat = [{
    attr-dict $operand `:` type($operand) `->` type($result)
  }];
  let hasVerifier = 0;
}

// -----

def SPIRV_GLUnpackUnorm2x16Op :
    SPIRV_GLUnpackUnormOp<"UnpackUnorm2x16", 61, 2> {
  let summary = "Unpack two unsigned normalized 16-bit integers.";

  let description = [{
    Extract the two 16-bit fields of a 32-bit integer, starting with the
    least significant bits. Divide each unsigned value by 65535.0 to
    produce a two-component vector of 32-bit floats.

    #### Example:

    ```mlir
    %v = spirv.GL.UnpackUnorm2x16 %p : i32 -> vector<2xf32>
    ```
  }];
}

// -----

def SPIRV_GLUnpackUnorm4x8Op :
    SPIRV_GLUnpackUnormOp<"UnpackUnorm4x8", 64, 4> {
  let summary = "Unpack four unsigned normalized 8-bit integers.";

  let description = [{
    Extract the four 8-bit fields of a 32-bit integer, starting with the
    least significant bits. Divide each unsigned value by 255.0 to
    produce a four-component vector of 32-bit floats.

    #### Example:

    ```mlir
    %v = spirv.GL.UnpackUnorm4x8 %p : i32 -> vector<4xf32>
    ```
  }];
}

#endif // MLIR_DIALECT_SPIRV_IR_GL_OPS
