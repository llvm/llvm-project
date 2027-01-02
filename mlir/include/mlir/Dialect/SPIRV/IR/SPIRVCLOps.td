//===- SPIRVCLOps.td - OpenCL extended insts spec file ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is the op definition spec of OpenCL extension ops.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_SPIRV_IR_CL_OPS
#define MLIR_DIALECT_SPIRV_IR_CL_OPS

include "mlir/Dialect/SPIRV/IR/SPIRVBase.td"

//===----------------------------------------------------------------------===//
// SPIR-V OpenCL opcode specification.
//===----------------------------------------------------------------------===//

// Base class for all OpenCL ops.
class SPIRV_CLOp<string mnemonic, int opcode, list<Trait> traits = []> :
  SPIRV_ExtInstOp<mnemonic, "CL", "OpenCL.std", opcode, traits> {

  let availability = [
    MinVersion<SPIRV_V_1_0>,
    MaxVersion<SPIRV_V_1_6>,
    Extension<[]>,
    Capability<[SPIRV_C_Kernel]>
  ];
}

class SPIRV_StorageClassIs<string operand, list<string> values> : PredOpTrait<
  "`" # operand # "` points to " # !interleave(values, " or ") # " storage",
  CPred<"::llvm::is_contained({::mlir::spirv::StorageClass::" #
          !interleave(values, ", ::mlir::spirv::StorageClass::") # "}, "
        "::llvm::cast<::mlir::spirv::PointerType>($" # operand #
          ".getType()).getStorageClass())">
>;

// Base class for OpenCL unary ops.
class SPIRV_CLUnaryOp<string mnemonic, int opcode, Type resultType,
                      Type operandType, list<Trait> traits = []> :
  SPIRV_CLOp<mnemonic, opcode, !listconcat([Pure], traits)> {

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<operandType>:$operand
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<resultType>:$result
  );

  let assemblyFormat = "$operand `:` type($operand) attr-dict";

  let hasVerifier = 0;
}

// Base class for OpenCL Unary arithmetic ops where return type matches
// the operand type.
class SPIRV_CLUnaryArithmeticOp<string mnemonic, int opcode, Type type,
                                list<Trait> traits = []> :
  SPIRV_CLUnaryOp<mnemonic, opcode, type, type,
                 traits # [SameOperandsAndResultType]>;

// Base class for OpenCL binary ops.
class SPIRV_CLBinaryOp<string mnemonic, int opcode, Type resultType,
                       Type operandType, list<Trait> traits = []> :
  SPIRV_CLOp<mnemonic, opcode, !listconcat([NoMemoryEffect], traits)> {

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<operandType>:$lhs,
    SPIRV_ScalarOrVectorOf<operandType>:$rhs
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<resultType>:$result
  );

  let hasVerifier = 0;
}

// Base class for OpenCL Binary arithmetic ops where operand types and
// return type matches.
class SPIRV_CLBinaryArithmeticOp<string mnemonic, int opcode, Type type,
                                 list<Trait> traits = []> :
  SPIRV_CLBinaryOp<mnemonic, opcode, type, type,
                  traits # [SameOperandsAndResultType]> {
  let assemblyFormat = "operands attr-dict `:` type($result)";
}

// Base class for OpenCL binary ops.
class SPIRV_CLTernaryOp<string mnemonic, int opcode, Type resultType,
                      Type operandType, list<Trait> traits = []> :
  SPIRV_CLOp<mnemonic, opcode, !listconcat([NoMemoryEffect], traits)> {

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<operandType>:$x,
    SPIRV_ScalarOrVectorOf<operandType>:$y,
    SPIRV_ScalarOrVectorOf<operandType>:$z
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<resultType>:$result
  );

  let hasVerifier = 0;
}

// Base class for OpenCL Ternary arithmetic ops where operand types and
// return type matches.
class SPIRV_CLTernaryArithmeticOp<string mnemonic, int opcode, Type type,
                                  list<Trait> traits = []> :
  SPIRV_CLTernaryOp<mnemonic, opcode, type, type,
                  traits # [SameOperandsAndResultType]> {
  let assemblyFormat = "operands attr-dict `:` type($result)";
}



// -----

def SPIRV_CLAtan2Op : SPIRV_CLBinaryArithmeticOp<"atan2", 7, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Compute the arc tangent of y / x.";

  let description = [{
    Result is an angle in radians.

    Result Type, y and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.atan2 %0, %1 : f32
    %3 = spirv.CL.atan2 %0, %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLAcosOp : SPIRV_CLUnaryArithmeticOp<"acos", 0, SPIRV_Float > {
  let summary = "Compute the arc cosine of x.";

  let description = [{
    Result is an angle in radians.

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.acos %0 : f32
    %3 = spirv.CL.acos %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLAcoshOp : SPIRV_CLUnaryArithmeticOp<"acosh", 1, SPIRV_Float > {
  let summary = "Compute the inverse hyperbolic cosine of x .";

  let description = [{
    Result is an angle in radians.

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.acosh %0 : f32
    %3 = spirv.CL.acosh %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLAsinOp : SPIRV_CLUnaryArithmeticOp<"asin", 3, SPIRV_Float > {
  let summary = "Compute the arc sine of x.";

  let description = [{
    Result is an angle in radians.

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.asin %0 : f32
    %3 = spirv.CL.asin %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLAsinhOp : SPIRV_CLUnaryArithmeticOp<"asinh", 4, SPIRV_Float > {
  let summary = "Compute the inverse hyperbolic sine of x.";

  let description = [{
    Result is an angle in radians.

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.asinh %0 : f32
    %3 = spirv.CL.asinh %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLAtanOp : SPIRV_CLUnaryArithmeticOp<"atan", 6, SPIRV_Float > {
  let summary = "Compute the arc tangent of x.";

  let description = [{
    Result is an angle in radians.

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.atan %0 : f32
    %3 = spirv.CL.atan %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLAtanhOp : SPIRV_CLUnaryArithmeticOp<"atanh", 8, SPIRV_Float > {
  let summary = "Compute the hyperbolic arc tangent of x.";

  let description = [{
    Result is an angle in radians.

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.atanh %0 : f32
    %3 = spirv.CL.atanh %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLCbrtOp : SPIRV_CLUnaryArithmeticOp<"cbrt", 11, SPIRV_Float> {
  let summary = "Compute the cube root of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.cbrt %0 : f32
    %3 = spirv.CL.cbrt %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLCeilOp : SPIRV_CLUnaryArithmeticOp<"ceil", 12, SPIRV_Float> {
  let summary = [{
    Round x to integral value using the round to positive infinity rounding
    mode.
  }];

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.ceil %0 : f32
    %3 = spirv.CL.ceil %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLCopysignOp : SPIRV_CLBinaryArithmeticOp<"copysign", 13, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Computes the value with the magnitude of x and the sign of y.";

  let description = [{
    Result Type, x and y must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.copysign %0, %1 : f32
    %3 = spirv.CL.copysign %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLCosOp : SPIRV_CLUnaryArithmeticOp<"cos", 14, SPIRV_Float> {
  let summary = "Compute the cosine of x radians.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.cos %0 : f32
    %3 = spirv.CL.cos %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLCoshOp : SPIRV_CLUnaryArithmeticOp<"cosh", 15, SPIRV_Float > {
  let summary = "Compute the hyperbolic cosine of x radians.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.cosh %0 : f32
    %3 = spirv.CL.cosh %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLErfcOp : SPIRV_CLUnaryArithmeticOp<"erfc", 17, SPIRV_Float> {
  let summary = [{
    Complementary error function of x.
  }];

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.erfc %0 : f32
    %3 = spirv.CL.erfc %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLErfOp : SPIRV_CLUnaryArithmeticOp<"erf", 18, SPIRV_Float> {
  let summary = [{
    Error function of x encountered in integrating the normal distribution.
  }];

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.erf %0 : f32
    %3 = spirv.CL.erf %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLExpOp : SPIRV_CLUnaryArithmeticOp<"exp", 19, SPIRV_Float> {
  let summary = "Exponentiation of Operand 1";

  let description = [{
    Compute the base-e exponential of x. (i.e. ex)

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand,
    must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.exp %0 : f32
    %3 = spirv.CL.exp %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLExp2Op : SPIRV_CLUnaryArithmeticOp<"exp2", 20, SPIRV_Float> {
  let summary = "Compute the base-2 exponential of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand,
    must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.exp2 %0 : f32
    %3 = spirv.CL.exp2 %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLExp10Op : SPIRV_CLUnaryArithmeticOp<"exp10", 21, SPIRV_Float> {
  let summary = "Compute the base-10 exponential of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand,
    must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.exp10 %0 : f32
    %3 = spirv.CL.exp10 %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLExpm1Op : SPIRV_CLUnaryArithmeticOp<"expm1", 22, SPIRV_Float> {
  let summary = "Compute the base-e exponential of x minus 1.0.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand,
    must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.expm1 %0 : f32
    %3 = spirv.CL.expm1 %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFAbsOp : SPIRV_CLUnaryArithmeticOp<"fabs", 23, SPIRV_Float> {
  let summary = "Absolute value of operand";

  let description = [{
    Compute the absolute value of x.

    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand,
    must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.fabs %0 : f32
    %3 = spirv.CL.fabs %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFMaxOp : SPIRV_CLBinaryArithmeticOp<"fmax", 27, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return maximum of two floating-point operands";

  let description = [{
    Returns y if x < y, otherwise it returns x. If one argument is a NaN,
    Fmax returns the other argument. If both arguments are NaNs, Fmax returns a NaN.

    Result Type, x and y must be floating-point or vector(2,3,4,8,16)
    of floating-point values.

    All of the operands, including the Result Type operand,
    must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.fmax %0, %1 : f32
    %3 = spirv.CL.fmax %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFMaxCommonOp : SPIRV_CLBinaryArithmeticOp<"fmax_common", 97, SPIRV_Float> {
  let summary = "Return maximum of two finite floating-point operands";

  let description = [{
    Returns y if x < y, otherwise it returns x. If x or y are infinite or NaN,
    the resulting values are poison.

    Result Type, x and y must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.fmax_common %0, %1 : f32
    %3 = spirv.CL.fmax_common %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFMinOp : SPIRV_CLBinaryArithmeticOp<"fmin", 28, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Return minimum of two floating-point operands";

  let description = [{
    Returns y if y < x, otherwise it returns x. If one argument is a NaN, Fmin returns the other argument.
    If both arguments are NaNs, Fmin returns a NaN.

    Result Type,x and y must be floating-point or vector(2,3,4,8,16) of floating-point values.

    All of the operands, including the Result Type operand, must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.fmin %0, %1 : f32
    %3 = spirv.CL.fmin %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFMinCommonOp : SPIRV_CLBinaryArithmeticOp<"fmin_common", 98, SPIRV_Float> {
  let summary = "Return minimum of two finite floating-point operands";

  let description = [{
    Returns y if y < x, otherwise it returns x. If x or y are infinite or NaN,
    the resulting values are poison.

    Result Type, x and y must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.fmin_common %0, %1 : f32
    %3 = spirv.CL.fmin_common %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFClampOp : SPIRV_CLTernaryArithmeticOp<"fclamp", 95, SPIRV_Float> {
  let summary = "Clamp x between min and max values.";

  let description = [{
    Returns min(max(x, minval), maxval). The resulting value is poison if
    minval > maxval.

    Result Type, x, minval and maxval must be floating-point or
    vector(2,3,4,8,16) of floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %0 = spirv.CL.fclamp %x, %min, %max : f32
    %1 = spirv.CL.fclamp %x, %min, %max : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFdimOp : SPIRV_CLBinaryArithmeticOp<"fdim", 24, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Compute the positive difference between x and y.";

  let description = [{
    Returns x - y if x > y, otherwise it returns +0.0.

    Result Type, x and y must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.fdim %0, %1 : f32
    %3 = spirv.CL.fdim %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFmodOp : SPIRV_CLBinaryArithmeticOp<"fmod", 29, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = [{
    Modulus. Returns x - y * trunc(x / y), with the same sign as x.
  }];

  let description = [{
    Result Type, x and y must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.fmod %0, %1 : f32
    %3 = spirv.CL.fmod %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFractOp : SPIRV_CLOp<"fract", 30, [
    AllTypesMatch<["x", "result"]>,
    TypesMatchWith<"`x` type matches pointee type of `ptr`",
                   "ptr", "x",
                   "::llvm::cast<::mlir::spirv::PointerType>($_self)"
                     ".getPointeeType()">,
    SPIRV_StorageClassIs<"ptr", ["CrossWorkgroup", "Workgroup", "Function",
                                 "Generic"]>]> {
  let summary = "Compute the fractional part of x.";

  let description = [{
    Result is fmin(x - floor(x), 0x1.fffffep-1f) and floor(x) is written to
    the memory that ptr points to.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    The ptr operand must be a pointer to a value of the same type as x, in
    the CrossWorkgroup, Workgroup, Function, or Generic storage class.

    Result Type must be the same type as the type of x. Results are computed
    per component.

    #### Example:

    ```mlir
    %fract = spirv.CL.fract %x, %ptr : f32, !spirv.ptr<f32, Function> -> f32
    %fract = spirv.CL.fract %x, %ptr : vector<3xf32>,
               !spirv.ptr<vector<3xf32>, Function> -> vector<3xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x,
    Arg<SPIRV_AnyPtr, "", [MemWrite]>:$ptr
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$result
  );

  let assemblyFormat = [{
    attr-dict $x `,` $ptr `:` type($x) `,` type($ptr) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_CLFrexpOp : SPIRV_CLOp<"frexp", 31, [
    AllTypesMatch<["x", "result"]>,
    SPIRV_StorageClassIs<"exp", ["CrossWorkgroup", "Workgroup", "Function",
                                 "Generic"]>]> {
  let summary = "Extract the mantissa and exponent from x.";

  let description = [{
    The mantissa is the return value and the exponent is written to the
    memory that exp points to.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    The exp operand must be a pointer to a 32-bit integer scalar or vector
    with the same number of components as x, in the CrossWorkgroup,
    Workgroup, Function, or Generic storage class.

    Result Type must be the same type as the type of x. Results are computed
    per component.

    #### Example:

    ```mlir
    %mant = spirv.CL.frexp %x, %exp : f32, !spirv.ptr<i32, Function> -> f32
    %mant = spirv.CL.frexp %x, %exp : vector<3xf32>,
              !spirv.ptr<vector<3xi32>, Function> -> vector<3xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x,
    Arg<SPIRV_AnyPtr, "", [MemWrite]>:$exp
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$result
  );

  let assemblyFormat = [{
    attr-dict $x `,` $exp `:` type($x) `,` type($exp) `->` type($result)
  }];

  let hasVerifier = 1;
}

// -----

def SPIRV_CLHypotOp : SPIRV_CLBinaryArithmeticOp<"hypot", 32, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Compute the square root of x^2 + y^2.";

  let description = [{
    Result Type, x and y must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.hypot %0, %1 : f32
    %3 = spirv.CL.hypot %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFloorOp : SPIRV_CLUnaryArithmeticOp<"floor", 25, SPIRV_Float> {
  let summary = [{
    Round x to the integral value using the round to negative infinity
    rounding mode.
  }];

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.floor %0 : f32
    %3 = spirv.CL.floor %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLFmaOp : SPIRV_CLTernaryArithmeticOp<"fma", 26, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = [{
    Compute the correctly rounded floating-point representation of the sum
    of c with the infinitely precise product of a and b. Rounding of
    intermediate products shall not occur. Edge case results are per the
    IEEE 754-2008 standard.
  }];

  let description = [{
    Result Type, a, b and c must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %0 = spirv.CL.fma %a, %b, %c : f32
    %1 = spirv.CL.fma %a, %b, %c : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLIlogbOp : SPIRV_CLOp<"ilogb", 33, [Pure, SameOperandsAndResultShape]> {
  let summary = "Return the exponent as an integer value.";

  let description = [{
    Result is the unbiased binary exponent of x, as a signed integer value.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    Result Type must be a scalar or vector whose component type is a 32-bit
    integer. The number of components in x and Result Type must be the same.
    Results are computed per component.

    #### Example:

    ```mlir
    %2 = spirv.CL.ilogb %0 : f32 -> i32
    %3 = spirv.CL.ilogb %1 : vector<3xf32> -> vector<3xi32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<AnyI32>:$result
  );

  let assemblyFormat = [{
    attr-dict $x `:` type($x) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_CLLdexpOp : SPIRV_CLOp<"ldexp", 34, [Pure, AllTypesMatch<["x", "y"]>]> {
  let summary = "Builds y such that y = significand * 2^exponent.";

  let description = [{
    Builds a floating-point number from x and the corresponding
    integral exponent of two in exp:

    significand * 2^exponent

    The operand x must be a scalar or vector whose component type is
    floating-point.

    The exp operand must be a scalar or vector with integer component type.
    The number of components in x and exp must be the same.

    Result Type must be the same type as the type of x. Results are computed
    per component.

    #### Example:

    ```mlir
    %y = spirv.CL.ldexp %x, %exp : f32, i32 -> f32
    %y = spirv.CL.ldexp %x, %exp : vector<3xf32>, vector<3xi32> -> vector<3xf32>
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
    attr-dict $x `,` $exp `:` type($x) `,` type($exp) `->` type($y)
  }];
}

// -----

def SPIRV_CLLogOp : SPIRV_CLUnaryArithmeticOp<"log", 37, SPIRV_Float> {
  let summary = "Compute the natural logarithm of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.log %0 : f32
    %3 = spirv.CL.log %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLLog2Op : SPIRV_CLUnaryArithmeticOp<"log2", 38, SPIRV_Float> {
  let summary = "Compute the base-2 logarithm of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.log2 %0 : f32
    %3 = spirv.CL.log2 %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLLog10Op : SPIRV_CLUnaryArithmeticOp<"log10", 39, SPIRV_Float> {
  let summary = "Compute the base-10 logarithm of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.log10 %0 : f32
    %3 = spirv.CL.log10 %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLLog1pOp : SPIRV_CLUnaryArithmeticOp<"log1p", 40, SPIRV_Float> {
  let summary = "Compute the natural logarithm of x + 1.0.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.log1p %0 : f32
    %3 = spirv.CL.log1p %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLMadOp : SPIRV_CLTernaryArithmeticOp<"mad", 42, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Compute a * b + c, possibly with reduced accuracy.";

  let description = [{
    mad may compute a * b + c with reduced accuracy in the embedded profile.
    On some hardware it may be faster than the expanded computation.

    Result Type, a, b and c must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %0 = spirv.CL.mad %a, %b, %c : f32
    %1 = spirv.CL.mad %a, %b, %c : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLMixOp : SPIRV_CLTernaryArithmeticOp<"mix", 99, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Returns the linear blend of x & y implemented as: x + (y - x) * a";

  let description = [{
    Result Type, x, y and a must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    Note: This instruction can be implemented using contractions such as mad
    or fma.

    #### Example:

    ```mlir
    %0 = spirv.CL.mix %a, %b, %c : f32
    %1 = spirv.CL.mix %a, %b, %c : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLNativeCosOp : SPIRV_CLUnaryArithmeticOp<"native_cos", 81, SPIRV_Float32> {
  let summary = "Compute cosine of x radians over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_cos %0 : f32
    %3 = spirv.CL.native_cos %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLNativeExpOp : SPIRV_CLUnaryArithmeticOp<"native_exp", 83, SPIRV_Float32> {
  let summary = "Compute the base-e exponential of x over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_exp %0 : f32
    %3 = spirv.CL.native_exp %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLNativeExp2Op : SPIRV_CLUnaryArithmeticOp<"native_exp2", 84, SPIRV_Float32> {
  let summary = "Compute the base-2 exponential of x over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_exp2 %0 : f32
    %3 = spirv.CL.native_exp2 %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLNativeLogOp : SPIRV_CLUnaryArithmeticOp<"native_log", 86, SPIRV_Float32> {
  let summary = "Compute natural logarithm of x over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_log %0 : f32
    %3 = spirv.CL.native_log %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLNativeLog2Op : SPIRV_CLUnaryArithmeticOp<"native_log2", 87, SPIRV_Float32> {
  let summary = "Compute a base 2 logarithm of x over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_log2 %0 : f32
    %3 = spirv.CL.native_log2 %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLNativeLog10Op : SPIRV_CLUnaryArithmeticOp<"native_log10", 88, SPIRV_Float32> {
  let summary = "Compute a base 10 logarithm of x over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_log10 %0 : f32
    %3 = spirv.CL.native_log10 %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLNativeSinOp : SPIRV_CLUnaryArithmeticOp<"native_sin", 92, SPIRV_Float32> {
  let summary = "Compute sine of x radians over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_sin %0 : f32
    %3 = spirv.CL.native_sin %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLNativeSqrtOp : SPIRV_CLUnaryArithmeticOp<"native_sqrt", 93, SPIRV_Float32> {
  let summary = "Compute square root of x over an implementation-defined range.";

  let description = [{
    The maximum error is implementation-defined.

    Result Type and x must be 32-bit floating-point or vector(2,3,4,8,16) of
    32-bit floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.native_sqrt %0 : f32
    %3 = spirv.CL.native_sqrt %1 : vector<4xf32>
    ```
  }];
}

// -----

def SPIRV_CLPowOp : SPIRV_CLBinaryArithmeticOp<"pow", 48, SPIRV_Float, [AlwaysSpeculatable]> {
  let summary = "Compute x to the power y.";

  let description = [{
    Result Type, x and y must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.pow %0, %1 : f32
    %3 = spirv.CL.pow %0, %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLPownOp : SPIRV_CLOp<"pown", 49, [Pure, AllTypesMatch<["x", "result"]>]> {
  let summary = "Compute x to the power y, where y is an integer.";

  let description = [{
    Result is x raised to the power y, where y is an integer.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    The y operand must be a scalar or vector with integer component type.
    The number of components in x and y must be the same.

    Result Type must be the same type as the type of x. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.CL.pown %0, %1 : f32, i32 -> f32
    %2 = spirv.CL.pown %0, %1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x,
    SPIRV_ScalarOrVectorOf<SPIRV_Integer>:$y
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$result
  );

  let assemblyFormat = [{
    attr-dict $x `,` $y `:` type($x) `,` type($y) `->` type($result)
  }];
}

// -----

def SPIRV_CLRintOp : SPIRV_CLUnaryArithmeticOp<"rint", 53, SPIRV_Float> {
  let summary = [{
    Round x to integral value (using round to nearest even rounding mode) in
    floating-point format.
  }];

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %0 = spirv.CL.rint %0 : f32
    %1 = spirv.CL.rint %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLRootnOp : SPIRV_CLOp<"rootn", 54, [Pure, AllTypesMatch<["x", "result"]>]> {
  let summary = "Compute the n-th root of x, where n is an integer.";

  let description = [{
    Result is the n-th root of x, where n is an integer.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    The n operand must be a scalar or vector with integer component type.
    The number of components in x and n must be the same.

    Result Type must be the same type as the type of x. Results are computed
    per component.

    #### Example:

    ```mlir
    %2 = spirv.CL.rootn %0, %1 : f32, i32 -> f32
    %2 = spirv.CL.rootn %0, %1 : vector<3xf32>, vector<3xi32> -> vector<3xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x,
    SPIRV_ScalarOrVectorOf<SPIRV_Integer>:$n
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$result
  );

  let assemblyFormat = [{
    attr-dict $x `,` $n `:` type($x) `,` type($n) `->` type($result)
  }];
}

// -----

def SPIRV_CLRoundOp : SPIRV_CLUnaryArithmeticOp<"round", 55, SPIRV_Float> {
  let summary = [{
    Return the integral value nearest to x rounding halfway cases away from
    zero, regardless of the current rounding direction.
  }];

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.round %0 : f32
    %3 = spirv.CL.round %0 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLRsqrtOp : SPIRV_CLUnaryArithmeticOp<"rsqrt", 56, SPIRV_Float> {
  let summary = "Compute inverse square root of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.rsqrt %0 : f32
    %3 = spirv.CL.rsqrt %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLSAbsOp : SPIRV_CLUnaryArithmeticOp<"s_abs", 141, SPIRV_Integer> {
  let summary = "Absolute value of operand";

  let description = [{
    Returns |x|, where x is treated as signed integer.

    Result Type and x must be integer or vector(2,3,4,8,16) of
    integer values.

    All of the operands, including the Result Type operand,
    must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.s_abs %0 : i32
    %3 = spirv.CL.s_abs %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLSAddSatOp : SPIRV_CLBinaryArithmeticOp<"s_add_sat", 143, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Saturating addition of two signed integer operands";

  let description = [{
    Returns the saturated value of x + y, where x and y are treated as
    signed integers.

    Result Type, x and y must be integer or vector(2,3,4,8,16) of integer
    values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.s_add_sat %0, %1 : i32
    %3 = spirv.CL.s_add_sat %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLUAddSatOp : SPIRV_CLBinaryArithmeticOp<"u_add_sat", 144, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Saturating addition of two unsigned integer operands";

  let description = [{
    Returns the saturated value of x + y, where x and y are treated as
    unsigned integers.

    Result Type, x and y must be integer or vector(2,3,4,8,16) of integer
    values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.u_add_sat %0, %1 : i32
    %3 = spirv.CL.u_add_sat %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLSClampOp : SPIRV_CLTernaryArithmeticOp<"s_clamp", 149, SPIRV_Integer> {
  let summary = "Clamp x between min and max values.";

  let description = [{
    Returns min(max(x, minval), maxval), where x, minval and maxval are
    interpreted as signed integers. The resulting value is poison if
    minval > maxval.

    Result Type, x, minval and maxval must be integer or vector(2,3,4,8,16)
    of integer values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %0 = spirv.CL.s_clamp %x, %min, %max : i32
    %1 = spirv.CL.s_clamp %x, %min, %max : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLUClampOp : SPIRV_CLTernaryArithmeticOp<"u_clamp", 150, SPIRV_Integer> {
  let summary = "Clamp x between min and max values.";

  let description = [{
    Returns min(max(x, minval), maxval), where x, minval and maxval are
    interpreted as unsigned integers. The resulting value is poison if
    minval > maxval.

    Result Type, x, minval and maxval must be integer or vector(2,3,4,8,16)
    of integer values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %0 = spirv.CL.u_clamp %x, %min, %max : i32
    %1 = spirv.CL.u_clamp %x, %min, %max : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLClzOp : SPIRV_CLUnaryArithmeticOp<"clz", 151, SPIRV_Integer> {
  let summary = "Count leading zeros in operand";

  let description = [{
    Returns the number of most-significant 0-bits in x.

    Result Type and x must be integer or vector(2,3,4,8,16) of
    integer values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.clz %0 : i32
    %3 = spirv.CL.clz %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLCtzOp : SPIRV_CLUnaryArithmeticOp<"ctz", 152, SPIRV_Integer> {
  let summary = "Count trailing zeros in operand";

  let description = [{
    Returns the number of least-significant 0-bits in x. If x is 0, the
    result is the bit width of x, or of the component type of x if x is a
    vector.

    Result Type and x must be integer or vector(2,3,4,8,16) of
    integer values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.ctz %0 : i32
    %3 = spirv.CL.ctz %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLSMaxOp : SPIRV_CLBinaryArithmeticOp<"s_max", 156, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return maximum of two signed integer operands";

  let description = [{
    Returns y if x < y, otherwise it returns x, where x and y are treated as signed integers.

    Result Type,x and y must be integer or vector(2,3,4,8,16) of integer values.

    All of the operands, including the Result Type operand, must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.s_max %0, %1 : i32
    %3 = spirv.CL.s_max %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLSMinOp : SPIRV_CLBinaryArithmeticOp<"s_min", 158, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return minimum of two signed integer operands";

  let description = [{
    Returns y if x < y, otherwise it returns x, where x and y are treated as signed integers.

    Result Type,x and y must be integer or vector(2,3,4,8,16) of integer values.

    All of the operands, including the Result Type operand, must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.s_min %0, %1 : i32
    %3 = spirv.CL.s_min %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLSSubSatOp : SPIRV_CLBinaryArithmeticOp<"s_sub_sat", 162, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Saturating subtraction of two signed integer operands";

  let description = [{
    Returns the saturated value of x - y, where x and y are treated as
    signed integers.

    Result Type, x and y must be integer or vector(2,3,4,8,16) of integer
    values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.s_sub_sat %0, %1 : i32
    %3 = spirv.CL.s_sub_sat %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLUSubSatOp : SPIRV_CLBinaryArithmeticOp<"u_sub_sat", 163, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Saturating subtraction of two unsigned integer operands";

  let description = [{
    Returns the saturated value of x - y, where x and y are treated as
    unsigned integers.

    Result Type, x and y must be integer or vector(2,3,4,8,16) of integer
    values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.u_sub_sat %0, %1 : i32
    %3 = spirv.CL.u_sub_sat %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLSinOp : SPIRV_CLUnaryArithmeticOp<"sin", 57, SPIRV_Float> {
  let summary = "Compute sine of x radians.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.sin %0 : f32
    %3 = spirv.CL.sin %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLSincosOp : SPIRV_CLOp<"sincos", 58, [
    AllTypesMatch<["x", "result"]>,
    TypesMatchWith<"`x` type matches pointee type of `cosval`",
                   "cosval", "x",
                   "::llvm::cast<::mlir::spirv::PointerType>($_self)"
                     ".getPointeeType()">,
    SPIRV_StorageClassIs<"cosval", ["CrossWorkgroup", "Workgroup", "Function",
                                    "Generic"]>]> {
  let summary = "Compute sine and cosine of x radians.";

  let description = [{
    The computed sine is the return value and the computed cosine is written
    to the memory that cosval points to.

    The operand x must be a scalar or vector whose component type is
    floating-point.

    The cosval operand must be a pointer to a value of the same type as x,
    in the CrossWorkgroup, Workgroup, Function, or Generic storage class.

    Result Type must be the same type as the type of x. Results are computed
    per component.

    #### Example:

    ```mlir
    %sin = spirv.CL.sincos %x, %cosval : f32, !spirv.ptr<f32, Function> -> f32
    %sin = spirv.CL.sincos %x, %cosval : vector<3xf32>,
             !spirv.ptr<vector<3xf32>, Function> -> vector<3xf32>
    ```
  }];

  let arguments = (ins
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$x,
    Arg<SPIRV_AnyPtr, "", [MemWrite]>:$cosval
  );

  let results = (outs
    SPIRV_ScalarOrVectorOf<SPIRV_Float>:$result
  );

  let assemblyFormat = [{
    attr-dict $x `,` $cosval `:` type($x) `,` type($cosval) `->` type($result)
  }];

  let hasVerifier = 0;
}

// -----

def SPIRV_CLSinhOp : SPIRV_CLUnaryArithmeticOp<"sinh", 59, SPIRV_Float > {
  let summary = "Compute hyperbolic sine of x radians.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.sinh %0 : f32
    %3 = spirv.CL.sinh %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLSqrtOp : SPIRV_CLUnaryArithmeticOp<"sqrt", 61, SPIRV_Float> {
  let summary = "Compute square root of x.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.sqrt %0 : f32
    %3 = spirv.CL.sqrt %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLTanOp : SPIRV_CLUnaryArithmeticOp<"tan", 62, SPIRV_Float > {
  let summary = "Compute tangent of x radians.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.tan %0 : f32
    %3 = spirv.CL.tan %1 : vector<4xf16>
    ```
  }];
}

// -----

def SPIRV_CLTanhOp : SPIRV_CLUnaryArithmeticOp<"tanh", 63, SPIRV_Float> {
  let summary = "Compute hyperbolic tangent of x radians.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.tanh %0 : f32
    %3 = spirv.CL.tanh %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLTruncOp : SPIRV_CLUnaryArithmeticOp<"trunc", 66, SPIRV_Float> {
  let summary = "Round to integral value using the round to zero rounding mode.";

  let description = [{
    Result Type and x must be floating-point or vector(2,3,4,8,16) of
    floating-point values.

    All of the operands, including the Result Type operand, must be of the
    same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.trunc %0 : f32
    %3 = spirv.CL.trunc %1 : vector<3xf16>
    ```
  }];
}

// -----

def SPIRV_CLUMaxOp : SPIRV_CLBinaryArithmeticOp<"u_max", 157, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return maximum of two unsigned integer operands";

  let description = [{
    Returns y if x < y, otherwise it returns x, where x and y are treated as unsigned integers.

    Result Type,x and y must be integer or vector(2,3,4,8,16) of integer values.

    All of the operands, including the Result Type operand, must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.u_max %0, %1 : i32
    %3 = spirv.CL.u_max %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLUMinOp : SPIRV_CLBinaryArithmeticOp<"u_min", 159, SPIRV_Integer, [AlwaysSpeculatable]> {
  let summary = "Return minimum of two unsigned integer operands";

  let description = [{
    Returns y if x < y, otherwise it returns x, where x and y are treated as unsigned integers.

    Result Type,x and y must be integer or vector(2,3,4,8,16) of integer values.

    All of the operands, including the Result Type operand, must be of the same type.

    #### Example:

    ```mlir
    %2 = spirv.CL.u_min %0, %1 : i32
    %3 = spirv.CL.u_min %0, %1 : vector<3xi16>
    ```
  }];
}

// -----

def SPIRV_CLVloadnOp : SPIRV_CLOp<"vloadn", 171, [
    SPIRV_StorageClassIs<"p", ["CrossWorkgroup", "Workgroup", "Function",
                               "UniformConstant", "Generic"]>]> {
  let summary = "Read a vector of n components from memory.";

  let description = [{
    Reads n components from the address computed as (p + (offset * n)) and
    creates a vector result value from the n components. Behavior is
    undefined if the computed address is not aligned to the size of the type
    p points to.

    The offset operand must be a 32-bit integer under the Physical32
    addressing model and a 64-bit integer under Physical64.

    The p operand must be a pointer to an integer or floating-point scalar,
    in the CrossWorkgroup, Workgroup, Function, UniformConstant, or Generic
    storage class.

    Result Type must be a vector of integer or floating-point values. Its
    component count must be equal to n and its component type must be equal
    to the type p points to.

    #### Example:

    ```mlir
    %0 = spirv.CL.vloadn %offset, %p, 4 : i64, !spirv.ptr<f32, CrossWorkgroup> -> vector<4xf32>
    ```
  }];

  let arguments = (ins
    SignlessOrUnsignedIntOfWidths<[32, 64]>:$offset,
    Arg<SPIRV_AnyPtr, "", [MemRead]>:$p,
    I32Attr:$n
  );

  let results = (outs
    SPIRV_VectorOf<SPIRV_Numerical>:$result
  );

  let assemblyFormat = [{
    $offset `,` $p `,` $n attr-dict `:` type($offset) `,` type($p) `->`
    type($result)
  }];

  let hasVerifier = 1;
}

// -----

def SPIRV_CLPrintfOp : SPIRV_CLOp<"printf", 184, []> {
  let summary = [{
    The printf extended instruction writes output to an implementation-
    defined stream such as stdout under control of the string pointed to by
    format that specifies how subsequent arguments are converted for output.
  }];

  let description = [{
    printf returns 0 if it was executed successfully and -1 otherwise.

    Result Type must be i32.

    Format must be a pointer(constant) to i8. If there are insufficient 
    arguments for the format, the behavior is undefined. If the format 
    is exhausted while arguments remain, the excess arguments are evaluated
    (as always) but are otherwise ignored. The printf instruction returns 
    when the end of the format string is encountered.

    <!-- End of AutoGen section -->

    #### Example:

    ```mlir
    %0 = spirv.CL.printf %fmt %1, %2  : !spirv.ptr<i8, UniformConstant>, i32, i32 -> i32
    ```
  }];

  let arguments = (ins
    Type<And<[SPIRV_IsPtrType,
              CPred<"::llvm::cast<::mlir::spirv::PointerType>($_self)"
                    ".getPointeeType().isInteger(8)">]>,
         "pointer to 8-bit integer">:$format,
    Variadic<SPIRV_Type>:$arguments
  );
  
   let results = (outs
    SPIRV_Int32:$result
  );

  let assemblyFormat = [{
   $format ( $arguments^ )? attr-dict `:`  type($format) ( `,` type($arguments)^ )? `->` type($result)
  }];

  let hasVerifier = 0;
}
#endif // MLIR_DIALECT_SPIRV_IR_CL_OPS
