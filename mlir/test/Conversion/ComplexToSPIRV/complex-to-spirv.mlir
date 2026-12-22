// RUN: mlir-opt --split-input-file --convert-complex-to-spirv %s | FileCheck %s

func.func @create_complex(%real: f32, %imag: f32) -> complex<f32> {
  %0 = complex.create %real, %imag : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @create_complex
//  CHECK-SAME: (%[[RE:.+]]: f32, %[[IM:.+]]: f32)
//       CHECK:   %[[CC:.+]] = spirv.CompositeConstruct %[[RE]], %[[IM]] : (f32, f32) -> vector<2xf32>
//       CHECK:   %[[CAST:.+]] = builtin.unrealized_conversion_cast %[[CC]] : vector<2xf32> to complex<f32>
//       CHECK:   return %[[CAST]] : complex<f32>


// -----

func.func @real_number(%arg: complex<f32>) -> f32 {
  %real = complex.re %arg : complex<f32>
  return %real : f32
}

// CHECK-LABEL: func.func @real_number
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[CAST:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[CAST]][0 : i32] : vector<2xf32>
//       CHECK:   return %[[RE]] : f32

// -----

func.func @imaginary_number(%arg: complex<f32>) -> f32 {
  %imaginary = complex.im %arg : complex<f32>
  return %imaginary: f32
}

// CHECK-LABEL: func.func @imaginary_number
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[CAST:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[CAST]][1 : i32] : vector<2xf32>
//       CHECK:   return %[[IM]] : f32

// -----

func.func @complex_const() -> complex<f32> {
  %cst = complex.constant [0x7FC00000 : f32, 0.000000e+00 : f32] : complex<f32>
  return %cst : complex<f32>
}

// CHECK-LABEL: func.func @complex_const()
//       CHECK:   spirv.Constant dense<[0x7FC00000, 0.000000e+00]> : vector<2xf32>

// -----

func.func @complex_add(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.add %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_add
//  CHECK-SAME: (%[[LHS:.+]]: complex<f32>, %[[RHS:.+]]: complex<f32>)
//   CHECK-DAG:   %[[LV:.+]] = builtin.unrealized_conversion_cast %[[LHS]] : complex<f32> to vector<2xf32>
//   CHECK-DAG:   %[[RV:.+]] = builtin.unrealized_conversion_cast %[[RHS]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[LRE:.+]] = spirv.CompositeExtract %[[LV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[LIM:.+]] = spirv.CompositeExtract %[[LV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[RRE:.+]] = spirv.CompositeExtract %[[RV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[RIM:.+]] = spirv.CompositeExtract %[[RV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.FAdd %[[LRE]], %[[RRE]] : f32
//       CHECK:   %[[IM:.+]] = spirv.FAdd %[[LIM]], %[[RIM]] : f32
//       CHECK:   %[[CC:.+]] = spirv.CompositeConstruct %[[RE]], %[[IM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_sub(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.sub %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_sub
//       CHECK:   spirv.FSub
//       CHECK:   spirv.FSub
//       CHECK:   spirv.CompositeConstruct

// -----

func.func @complex_mul(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.mul %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_mul
//  CHECK-SAME: (%[[LHS:.+]]: complex<f32>, %[[RHS:.+]]: complex<f32>)
//   CHECK-DAG:   %[[LV:.+]] = builtin.unrealized_conversion_cast %[[LHS]] : complex<f32> to vector<2xf32>
//   CHECK-DAG:   %[[RV:.+]] = builtin.unrealized_conversion_cast %[[RHS]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[A:.+]] = spirv.CompositeExtract %[[LV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[B:.+]] = spirv.CompositeExtract %[[LV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[C:.+]] = spirv.CompositeExtract %[[RV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[D:.+]] = spirv.CompositeExtract %[[RV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[AC:.+]] = spirv.FMul %[[A]], %[[C]] : f32
//       CHECK:   %[[BD:.+]] = spirv.FMul %[[B]], %[[D]] : f32
//       CHECK:   %[[AD:.+]] = spirv.FMul %[[A]], %[[D]] : f32
//       CHECK:   %[[BC:.+]] = spirv.FMul %[[B]], %[[C]] : f32
//       CHECK:   %[[RE:.+]] = spirv.FSub %[[AC]], %[[BD]] : f32
//       CHECK:   %[[IM:.+]] = spirv.FAdd %[[AD]], %[[BC]] : f32
//       CHECK:   %[[CC:.+]] = spirv.CompositeConstruct %[[RE]], %[[IM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_div(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.div %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_div
//  CHECK-SAME: (%[[LHS:.+]]: complex<f32>, %[[RHS:.+]]: complex<f32>)
//   CHECK-DAG:   %[[LV:.+]] = builtin.unrealized_conversion_cast %[[LHS]] : complex<f32> to vector<2xf32>
//   CHECK-DAG:   %[[RV:.+]] = builtin.unrealized_conversion_cast %[[RHS]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[A:.+]] = spirv.CompositeExtract %[[LV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[B:.+]] = spirv.CompositeExtract %[[LV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[C:.+]] = spirv.CompositeExtract %[[RV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[D:.+]] = spirv.CompositeExtract %[[RV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[AC:.+]] = spirv.FMul %[[A]], %[[C]] : f32
//       CHECK:   %[[BD:.+]] = spirv.FMul %[[B]], %[[D]] : f32
//       CHECK:   %[[BC:.+]] = spirv.FMul %[[B]], %[[C]] : f32
//       CHECK:   %[[AD:.+]] = spirv.FMul %[[A]], %[[D]] : f32
//       CHECK:   %[[CC2:.+]] = spirv.FMul %[[C]], %[[C]] : f32
//       CHECK:   %[[DD:.+]] = spirv.FMul %[[D]], %[[D]] : f32
//       CHECK:   %[[DENOM:.+]] = spirv.FAdd %[[CC2]], %[[DD]] : f32
//       CHECK:   %[[NRE:.+]] = spirv.FAdd %[[AC]], %[[BD]] : f32
//       CHECK:   %[[NIM:.+]] = spirv.FSub %[[BC]], %[[AD]] : f32
//       CHECK:   %[[RE:.+]] = spirv.FDiv %[[NRE]], %[[DENOM]] : f32
//       CHECK:   %[[IM:.+]] = spirv.FDiv %[[NIM]], %[[DENOM]] : f32
//       CHECK:   %[[CC:.+]] = spirv.CompositeConstruct %[[RE]], %[[IM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_eq(%lhs: complex<f32>, %rhs: complex<f32>) -> i1 {
  %0 = complex.eq %lhs, %rhs : complex<f32>
  return %0 : i1
}

// CHECK-LABEL: func.func @complex_eq
//  CHECK-SAME: (%[[LHS:.+]]: complex<f32>, %[[RHS:.+]]: complex<f32>)
//   CHECK-DAG:   %[[LV:.+]] = builtin.unrealized_conversion_cast %[[LHS]] : complex<f32> to vector<2xf32>
//   CHECK-DAG:   %[[RV:.+]] = builtin.unrealized_conversion_cast %[[RHS]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[LRE:.+]] = spirv.CompositeExtract %[[LV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[LIM:.+]] = spirv.CompositeExtract %[[LV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[RRE:.+]] = spirv.CompositeExtract %[[RV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[RIM:.+]] = spirv.CompositeExtract %[[RV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[REQ:.+]] = spirv.FOrdEqual %[[LRE]], %[[RRE]] : f32
//       CHECK:   %[[IMEQ:.+]] = spirv.FOrdEqual %[[LIM]], %[[RIM]] : f32
//       CHECK:   %[[EQ:.+]] = spirv.LogicalAnd %[[REQ]], %[[IMEQ]] : i1
//       CHECK:   return %[[EQ]] : i1

// -----

func.func @complex_neq(%lhs: complex<f32>, %rhs: complex<f32>) -> i1 {
  %0 = complex.neq %lhs, %rhs : complex<f32>
  return %0 : i1
}

// CHECK-LABEL: func.func @complex_neq
//  CHECK-SAME: (%[[LHS:.+]]: complex<f32>, %[[RHS:.+]]: complex<f32>)
//   CHECK-DAG:   %[[LV:.+]] = builtin.unrealized_conversion_cast %[[LHS]] : complex<f32> to vector<2xf32>
//   CHECK-DAG:   %[[RV:.+]] = builtin.unrealized_conversion_cast %[[RHS]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[LRE:.+]] = spirv.CompositeExtract %[[LV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[LIM:.+]] = spirv.CompositeExtract %[[LV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[RRE:.+]] = spirv.CompositeExtract %[[RV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[RIM:.+]] = spirv.CompositeExtract %[[RV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[RNE:.+]] = spirv.FUnordNotEqual %[[LRE]], %[[RRE]] : f32
//       CHECK:   %[[IMNE:.+]] = spirv.FUnordNotEqual %[[LIM]], %[[RIM]] : f32
//       CHECK:   %[[NE:.+]] = spirv.LogicalOr %[[RNE]], %[[IMNE]] : i1
//       CHECK:   return %[[NE]] : i1

// -----

func.func @complex_neg(%arg: complex<f32>) -> complex<f32> {
  %neg = complex.neg %arg : complex<f32>
  return %neg : complex<f32>
}

// CHECK-LABEL: func.func @complex_neg
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[NRE:.+]] = spirv.FNegate %[[RE]] : f32
//       CHECK:   %[[NIM:.+]] = spirv.FNegate %[[IM]] : f32
//       CHECK:   %[[CC:.+]] = spirv.CompositeConstruct %[[NRE]], %[[NIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_conj(%arg: complex<f32>) -> complex<f32> {
  %conj = complex.conj %arg : complex<f32>
  return %conj : complex<f32>
}

// CHECK-LABEL: func.func @complex_conj
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[NIM:.+]] = spirv.FNegate %[[IM]] : f32
//       CHECK:   %[[CC:.+]] = spirv.CompositeConstruct %[[RE]], %[[NIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_abs(%arg: complex<f32>) -> f32 {
  %abs = complex.abs %arg : complex<f32>
  return %abs : f32
}

// CHECK-LABEL: func.func @complex_abs
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[RESQ:.+]] = spirv.FMul %[[RE]], %[[RE]] : f32
//       CHECK:   %[[IMSQ:.+]] = spirv.FMul %[[IM]], %[[IM]] : f32
//       CHECK:   %[[SUM:.+]] = spirv.FAdd %[[RESQ]], %[[IMSQ]] : f32
//       CHECK:   %[[ABS:.+]] = spirv.GL.Sqrt %[[SUM]] : f32
//       CHECK:   return %[[ABS]] : f32

// -----

func.func @complex_tan(%arg: complex<f32>) -> complex<f32> {
  %tan = complex.tan %arg : complex<f32>
  return %tan : complex<f32>
}

// CHECK-LABEL: func.func @complex_tan
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[TWO:.+]] = spirv.Constant 2.000000e+00 : f32
//       CHECK:   %[[TWORE:.+]] = spirv.FMul %[[RE]], %[[TWO]] : f32
//       CHECK:   %[[TWOIM:.+]] = spirv.FMul %[[IM]], %[[TWO]] : f32
//       CHECK:   %[[RSIN:.+]] = spirv.GL.Sin %[[TWORE]] : f32
//       CHECK:   %[[RCOS:.+]] = spirv.GL.Cos %[[TWORE]] : f32
//       CHECK:   %[[ISIN:.+]] = spirv.GL.Sinh %[[TWOIM]] : f32
//       CHECK:   %[[ICOS:.+]] = spirv.GL.Cosh %[[TWOIM]] : f32
//       CHECK:   %[[DENOM:.+]] = spirv.FAdd %[[RCOS]], %[[ICOS]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FDiv %[[RSIN]], %[[DENOM]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FDiv %[[ISIN]], %[[DENOM]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_tanh(%arg: complex<f32>) -> complex<f32> {
  %tanh = complex.tanh %arg : complex<f32>
  return %tanh : complex<f32>
}

// CHECK-LABEL: func.func @complex_tanh
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[TWO:.+]] = spirv.Constant 2.000000e+00 : f32
//       CHECK:   %[[TWORE:.+]] = spirv.FMul %[[RE]], %[[TWO]] : f32
//       CHECK:   %[[TWOIM:.+]] = spirv.FMul %[[IM]], %[[TWO]] : f32
//       CHECK:   %[[SIN:.+]] = spirv.GL.Sin %[[TWOIM]] : f32
//       CHECK:   %[[COS:.+]] = spirv.GL.Cos %[[TWOIM]] : f32
//       CHECK:   %[[SINH:.+]] = spirv.GL.Sinh %[[TWORE]] : f32
//       CHECK:   %[[COSH:.+]] = spirv.GL.Cosh %[[TWORE]] : f32
//       CHECK:   %[[DENOM:.+]] = spirv.FAdd %[[COS]], %[[COSH]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FDiv %[[SIN]], %[[DENOM]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FDiv %[[SINH]], %[[DENOM]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Kernel], []>, #spirv.resource_limits<>>
} {

func.func @complex_abs_opencl(%arg: complex<f32>) -> f32 {
  %abs = complex.abs %arg : complex<f32>
  return %abs : f32
}

// CHECK-LABEL: func.func @complex_abs_opencl
//       CHECK:   spirv.FMul
//       CHECK:   spirv.FMul
//       CHECK:   %[[SUM:.+]] = spirv.FAdd
//       CHECK:   spirv.CL.sqrt %[[SUM]] : f32

}

// -----

func.func @complex_angle(%arg: complex<f32>) -> f32 {
  %angle = complex.angle %arg : complex<f32>
  return %angle : f32
}

// CHECK-LABEL: func.func @complex_angle
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[ANGLE:.+]] = spirv.GL.Atan2 %[[IM]], %[[RE]] : f32
//       CHECK:   return %[[ANGLE]] : f32

// -----

module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Kernel], []>, #spirv.resource_limits<>>
} {

func.func @complex_angle_opencl(%arg: complex<f32>) -> f32 {
  %angle = complex.angle %arg : complex<f32>
  return %angle : f32
}

// CHECK-LABEL: func.func @complex_angle_opencl
//       CHECK:   spirv.CL.atan2

}

// -----

func.func @complex_sign(%arg: complex<f32>) -> complex<f32> {
  %sign = complex.sign %arg : complex<f32>
  return %sign : complex<f32>
}

// CHECK-LABEL: func.func @complex_sign
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[ABSRE:.+]] = spirv.GL.FAbs %[[RE]] : f32
//       CHECK:   %[[ABSIM:.+]] = spirv.GL.FAbs %[[IM]] : f32
//       CHECK:   %[[MAX:.+]] = spirv.GL.FMax %[[ABSRE]], %[[ABSIM]] : f32
//       CHECK:   %[[MIN:.+]] = spirv.GL.FMin %[[ABSRE]], %[[ABSIM]] : f32
//       CHECK:   %[[RATIO:.+]] = spirv.FDiv %[[MIN]], %[[MAX]] : f32
//       CHECK:   %[[RATIOSQ:.+]] = spirv.FMul %[[RATIO]], %[[RATIO]] : f32
//       CHECK:   %[[ONE:.+]] = spirv.Constant 1.000000e+00 : f32
//       CHECK:   %[[SUM:.+]] = spirv.FAdd %[[RATIOSQ]], %[[ONE]] : f32
//       CHECK:   %[[SQRT:.+]] = spirv.GL.Sqrt %[[SUM]] : f32
//       CHECK:   %[[ABS:.+]] = spirv.FMul %[[MAX]], %[[SQRT]] : f32
//       CHECK:   %[[SIGNRE:.+]] = spirv.FDiv %[[RE]], %[[ABS]] : f32
//       CHECK:   %[[SIGNIM:.+]] = spirv.FDiv %[[IM]], %[[ABS]] : f32
//       CHECK:   %[[ZERO:.+]] = spirv.Constant 0.000000e+00 : f32
//       CHECK:   %[[REZ:.+]] = spirv.FOrdEqual %[[RE]], %[[ZERO]] : f32
//       CHECK:   %[[IMZ:.+]] = spirv.FOrdEqual %[[IM]], %[[ZERO]] : f32
//       CHECK:   %[[ISZERO:.+]] = spirv.LogicalAnd %[[REZ]], %[[IMZ]] : i1
//       CHECK:   %[[SELRE:.+]] = spirv.Select %[[ISZERO]], %[[RE]], %[[SIGNRE]] : i1, f32
//       CHECK:   %[[SELIM:.+]] = spirv.Select %[[ISZERO]], %[[IM]], %[[SIGNIM]] : i1, f32
//       CHECK:   %[[RESULT:.+]] = spirv.CompositeConstruct %[[SELRE]], %[[SELIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_sin(%arg: complex<f32>) -> complex<f32> {
  %sin = complex.sin %arg : complex<f32>
  return %sin : complex<f32>
}

// CHECK-LABEL: func.func @complex_sin
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[SIN:.+]] = spirv.GL.Sin %[[RE]] : f32
//       CHECK:   %[[COS:.+]] = spirv.GL.Cos %[[RE]] : f32
//       CHECK:   %[[SINH:.+]] = spirv.GL.Sinh %[[IM]] : f32
//       CHECK:   %[[COSH:.+]] = spirv.GL.Cosh %[[IM]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FMul %[[SIN]], %[[COSH]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FMul %[[COS]], %[[SINH]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_cos(%arg: complex<f32>) -> complex<f32> {
  %cos = complex.cos %arg : complex<f32>
  return %cos : complex<f32>
}

// CHECK-LABEL: func.func @complex_cos
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[SIN:.+]] = spirv.GL.Sin %[[RE]] : f32
//       CHECK:   %[[COS:.+]] = spirv.GL.Cos %[[RE]] : f32
//       CHECK:   %[[SINH:.+]] = spirv.GL.Sinh %[[IM]] : f32
//       CHECK:   %[[COSH:.+]] = spirv.GL.Cosh %[[IM]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FMul %[[COS]], %[[COSH]] : f32
//       CHECK:   %[[MUL:.+]] = spirv.FMul %[[SIN]], %[[SINH]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FNegate %[[MUL]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Kernel], []>, #spirv.resource_limits<>>
} {

func.func @complex_sin_opencl(%arg: complex<f32>) -> complex<f32> {
  %sin = complex.sin %arg : complex<f32>
  return %sin : complex<f32>
}

// CHECK-LABEL: func.func @complex_sin_opencl
//       CHECK:   spirv.CL.sin
//       CHECK:   spirv.CL.cos
//       CHECK:   spirv.CL.sinh
//       CHECK:   spirv.CL.cosh

func.func @complex_cos_opencl(%arg: complex<f32>) -> complex<f32> {
  %cos = complex.cos %arg : complex<f32>
  return %cos : complex<f32>
}

// CHECK-LABEL: func.func @complex_cos_opencl
//       CHECK:   spirv.CL.sin
//       CHECK:   spirv.CL.cos
//       CHECK:   spirv.CL.sinh
//       CHECK:   spirv.CL.cosh

}

// -----

func.func @complex_exp(%arg: complex<f32>) -> complex<f32> {
  %exp = complex.exp %arg : complex<f32>
  return %exp : complex<f32>
}

// CHECK-LABEL: func.func @complex_exp
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[EXPRE:.+]] = spirv.GL.Exp %[[RE]] : f32
//       CHECK:   %[[SINIM:.+]] = spirv.GL.Sin %[[IM]] : f32
//       CHECK:   %[[COSIM:.+]] = spirv.GL.Cos %[[IM]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FMul %[[EXPRE]], %[[COSIM]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FMul %[[EXPRE]], %[[SINIM]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_expm1(%arg: complex<f32>) -> complex<f32> {
  %expm1 = complex.expm1 %arg : complex<f32>
  return %expm1 : complex<f32>
}

// CHECK-LABEL: func.func @complex_expm1
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[EXPRE:.+]] = spirv.GL.Exp %[[RE]] : f32
//       CHECK:   %[[SINIM:.+]] = spirv.GL.Sin %[[IM]] : f32
//       CHECK:   %[[COSIM:.+]] = spirv.GL.Cos %[[IM]] : f32
//       CHECK:   %[[EXPCOS:.+]] = spirv.FMul %[[EXPRE]], %[[COSIM]] : f32
//       CHECK:   %[[ONE:.+]] = spirv.Constant 1.000000e+00 : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FSub %[[EXPCOS]], %[[ONE]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FMul %[[EXPRE]], %[[SINIM]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_sqrt(%arg: complex<f32>) -> complex<f32> {
  %sqrt = complex.sqrt %arg : complex<f32>
  return %sqrt : complex<f32>
}

// CHECK-LABEL: func.func @complex_sqrt
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[ABSRE:.+]] = spirv.GL.FAbs %[[RE]] : f32
//       CHECK:   %[[ABSIM:.+]] = spirv.GL.FAbs %[[IM]] : f32
//       CHECK:   %[[MAX:.+]] = spirv.GL.FMax %[[ABSRE]], %[[ABSIM]] : f32
//       CHECK:   %[[MIN:.+]] = spirv.GL.FMin %[[ABSRE]], %[[ABSIM]] : f32
//       CHECK:   %[[RATIO:.+]] = spirv.FDiv %[[MIN]], %[[MAX]] : f32
//       CHECK:   %[[RATIOSQ:.+]] = spirv.FMul %[[RATIO]], %[[RATIO]] : f32
//       CHECK:   %[[ONE:.+]] = spirv.Constant 1.000000e+00 : f32
//       CHECK:   %[[SUM:.+]] = spirv.FAdd %[[RATIOSQ]], %[[ONE]] : f32
//       CHECK:   %[[SQRT:.+]] = spirv.GL.Sqrt %[[SUM]] : f32
//       CHECK:   %[[ABS:.+]] = spirv.FMul %[[MAX]], %[[SQRT]] : f32
//       CHECK:   %[[FINALABS:.+]] = spirv.GL.Sqrt %[[ABS]] : f32
//       CHECK:   %[[ANGLE:.+]] = spirv.GL.Atan2 %[[IM]], %[[RE]] : f32
//       CHECK:   %[[SCALE:.+]] = spirv.Constant 5.000000e-01 : f32
//       CHECK:   %[[SCALEDANGLE:.+]] = spirv.FMul %[[ANGLE]], %[[SCALE]] : f32
//       CHECK:   %[[COS:.+]] = spirv.GL.Cos %[[SCALEDANGLE]] : f32
//       CHECK:   %[[SIN:.+]] = spirv.GL.Sin %[[SCALEDANGLE]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FMul %[[FINALABS]], %[[COS]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FMul %[[FINALABS]], %[[SIN]] : f32
//       CHECK:   %[[ZERO:.+]] = spirv.Constant 0.000000e+00 : f32
//       CHECK:   %[[REZ:.+]] = spirv.FOrdEqual %[[RE]], %[[ZERO]] : f32
//       CHECK:   %[[IMZ:.+]] = spirv.FOrdEqual %[[IM]], %[[ZERO]] : f32
//       CHECK:   %[[ISZERO:.+]] = spirv.LogicalAnd %[[REZ]], %[[IMZ]] : i1
//       CHECK:   %[[ZRE:.+]] = spirv.Constant 0.000000e+00 : f32
//       CHECK:   %[[ZIM:.+]] = spirv.Constant 0.000000e+00 : f32
//       CHECK:   %[[SELRE:.+]] = spirv.Select %[[ISZERO]], %[[ZRE]], %[[RESRE]] : i1, f32
//       CHECK:   %[[SELIM:.+]] = spirv.Select %[[ISZERO]], %[[ZIM]], %[[RESIM]] : i1, f32
//       CHECK:   spirv.CompositeConstruct %[[SELRE]], %[[SELIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_rsqrt(%arg: complex<f32>) -> complex<f32> {
  %rsqrt = complex.rsqrt %arg : complex<f32>
  return %rsqrt : complex<f32>
}

// CHECK-LABEL: func.func @complex_rsqrt
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[ABSRE:.+]] = spirv.GL.FAbs %[[RE]] : f32
//       CHECK:   %[[ABSIM:.+]] = spirv.GL.FAbs %[[IM]] : f32
//       CHECK:   %[[MAX:.+]] = spirv.GL.FMax %[[ABSRE]], %[[ABSIM]] : f32
//       CHECK:   %[[MIN:.+]] = spirv.GL.FMin %[[ABSRE]], %[[ABSIM]] : f32
//       CHECK:   %[[RATIO:.+]] = spirv.FDiv %[[MIN]], %[[MAX]] : f32
//       CHECK:   %[[RATIOSQ:.+]] = spirv.FMul %[[RATIO]], %[[RATIO]] : f32
//       CHECK:   %[[ONE:.+]] = spirv.Constant 1.000000e+00 : f32
//       CHECK:   %[[SUM:.+]] = spirv.FAdd %[[RATIOSQ]], %[[ONE]] : f32
//       CHECK:   %[[SQRT:.+]] = spirv.GL.Sqrt %[[SUM]] : f32
//       CHECK:   %[[ABS:.+]] = spirv.FMul %[[MAX]], %[[SQRT]] : f32
//       CHECK:   %[[FINALABS:.+]] = spirv.GL.InverseSqrt %[[ABS]] : f32
//       CHECK:   %[[ANGLE:.+]] = spirv.GL.Atan2 %[[IM]], %[[RE]] : f32
//       CHECK:   %[[SCALE:.+]] = spirv.Constant -5.000000e-01 : f32
//       CHECK:   %[[SCALEDANGLE:.+]] = spirv.FMul %[[ANGLE]], %[[SCALE]] : f32
//       CHECK:   %[[COS:.+]] = spirv.GL.Cos %[[SCALEDANGLE]] : f32
//       CHECK:   %[[SIN:.+]] = spirv.GL.Sin %[[SCALEDANGLE]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FMul %[[FINALABS]], %[[COS]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FMul %[[FINALABS]], %[[SIN]] : f32
//       CHECK:   %[[ZERO:.+]] = spirv.Constant 0.000000e+00 : f32
//       CHECK:   %[[REZ:.+]] = spirv.FOrdEqual %[[RE]], %[[ZERO]] : f32
//       CHECK:   %[[IMZ:.+]] = spirv.FOrdEqual %[[IM]], %[[ZERO]] : f32
//       CHECK:   %[[ISZERO:.+]] = spirv.LogicalAnd %[[REZ]], %[[IMZ]] : i1
//       CHECK:   %[[ZRE:.+]] = spirv.Constant 0x7F800000 : f32
//       CHECK:   %[[ZIM:.+]] = spirv.Constant 0x7FC00000 : f32
//       CHECK:   %[[SELRE:.+]] = spirv.Select %[[ISZERO]], %[[ZRE]], %[[RESRE]] : i1, f32
//       CHECK:   %[[SELIM:.+]] = spirv.Select %[[ISZERO]], %[[ZIM]], %[[RESIM]] : i1, f32
//       CHECK:   spirv.CompositeConstruct %[[SELRE]], %[[SELIM]] : (f32, f32) -> vector<2xf32>

// -----

module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Kernel], []>, #spirv.resource_limits<>>
} {

func.func @complex_exp_opencl(%arg: complex<f32>) -> complex<f32> {
  %exp = complex.exp %arg : complex<f32>
  return %exp : complex<f32>
}

// CHECK-LABEL: func.func @complex_exp_opencl
//       CHECK:   spirv.CL.exp
//       CHECK:   spirv.CL.sin
//       CHECK:   spirv.CL.cos

func.func @complex_expm1_opencl(%arg: complex<f32>) -> complex<f32> {
  %expm1 = complex.expm1 %arg : complex<f32>
  return %expm1 : complex<f32>
}

// CHECK-LABEL: func.func @complex_expm1_opencl
//       CHECK:   spirv.CL.exp
//       CHECK:   spirv.CL.sin
//       CHECK:   spirv.CL.cos
//       CHECK:   spirv.FSub

func.func @complex_sqrt_opencl(%arg: complex<f32>) -> complex<f32> {
  %sqrt = complex.sqrt %arg : complex<f32>
  return %sqrt : complex<f32>
}

// CHECK-LABEL: func.func @complex_sqrt_opencl
//       CHECK:   spirv.CL.sqrt
//       CHECK:   spirv.CL.sqrt
//       CHECK:   spirv.CL.atan2

func.func @complex_rsqrt_opencl(%arg: complex<f32>) -> complex<f32> {
  %rsqrt = complex.rsqrt %arg : complex<f32>
  return %rsqrt : complex<f32>
}

// CHECK-LABEL: func.func @complex_rsqrt_opencl
//       CHECK:   spirv.CL.sqrt
//       CHECK:   spirv.CL.rsqrt
//       CHECK:   spirv.CL.atan2

func.func @complex_tan_opencl(%arg: complex<f32>) -> complex<f32> {
  %tan = complex.tan %arg : complex<f32>
  return %tan : complex<f32>
}

// CHECK-LABEL: func.func @complex_tan_opencl
//       CHECK:   spirv.CL.sin
//       CHECK:   spirv.CL.cos
//       CHECK:   spirv.CL.sinh
//       CHECK:   spirv.CL.cosh

func.func @complex_tanh_opencl(%arg: complex<f32>) -> complex<f32> {
  %tanh = complex.tanh %arg : complex<f32>
  return %tanh : complex<f32>
}

// CHECK-LABEL: func.func @complex_tanh_opencl
//       CHECK:   spirv.CL.sin
//       CHECK:   spirv.CL.cos
//       CHECK:   spirv.CL.sinh
//       CHECK:   spirv.CL.cosh

}

// -----

func.func @complex_log(%arg: complex<f32>) -> complex<f32> {
  %log = complex.log %arg : complex<f32>
  return %log : complex<f32>
}

// CHECK-LABEL: func.func @complex_log
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[RESQ:.+]] = spirv.FMul %[[RE]], %[[RE]] : f32
//       CHECK:   %[[IMSQ:.+]] = spirv.FMul %[[IM]], %[[IM]] : f32
//       CHECK:   %[[SUM:.+]] = spirv.FAdd %[[RESQ]], %[[IMSQ]] : f32
//       CHECK:   %[[ABS:.+]] = spirv.GL.Sqrt %[[SUM]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.GL.Log %[[ABS]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.GL.Atan2 %[[IM]], %[[RE]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

func.func @complex_log1p(%arg: complex<f32>) -> complex<f32> {
  %log1p = complex.log1p %arg : complex<f32>
  return %log1p : complex<f32>
}

// CHECK-LABEL: func.func @complex_log1p
//  CHECK-SAME: %[[ARG:.+]]: complex<f32>
//       CHECK:   %[[V:.+]] = builtin.unrealized_conversion_cast %[[ARG]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[RE:.+]] = spirv.CompositeExtract %[[V]][0 : i32] : vector<2xf32>
//       CHECK:   %[[IM:.+]] = spirv.CompositeExtract %[[V]][1 : i32] : vector<2xf32>
//       CHECK:   %[[ONE:.+]] = spirv.Constant 1.000000e+00 : f32
//       CHECK:   %[[ONEPRE:.+]] = spirv.FAdd %[[ONE]], %[[RE]] : f32
//       CHECK:   %[[RESQ:.+]] = spirv.FMul %[[ONEPRE]], %[[ONEPRE]] : f32
//       CHECK:   %[[IMSQ:.+]] = spirv.FMul %[[IM]], %[[IM]] : f32
//       CHECK:   %[[SUM:.+]] = spirv.FAdd %[[RESQ]], %[[IMSQ]] : f32
//       CHECK:   %[[ABS:.+]] = spirv.GL.Sqrt %[[SUM]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.GL.Log %[[ABS]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.GL.Atan2 %[[IM]], %[[ONEPRE]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Kernel], []>, #spirv.resource_limits<>>
} {

func.func @complex_log_opencl(%arg: complex<f32>) -> complex<f32> {
  %log = complex.log %arg : complex<f32>
  return %log : complex<f32>
}

// CHECK-LABEL: func.func @complex_log_opencl
//       CHECK:   spirv.CL.sqrt
//       CHECK:   spirv.CL.log
//       CHECK:   spirv.CL.atan2

func.func @complex_log1p_opencl(%arg: complex<f32>) -> complex<f32> {
  %log1p = complex.log1p %arg : complex<f32>
  return %log1p : complex<f32>
}

// CHECK-LABEL: func.func @complex_log1p_opencl
//       CHECK:   spirv.Constant 1.000000e+00 : f32
//       CHECK:   spirv.CL.sqrt
//       CHECK:   spirv.CL.log
//       CHECK:   spirv.CL.atan2

}

// -----

func.func @complex_atan2(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.atan2 %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_atan2
//  CHECK-SAME: (%[[LHS:.+]]: complex<f32>, %[[RHS:.+]]: complex<f32>)
//   CHECK-DAG:   %[[LV:.+]] = builtin.unrealized_conversion_cast %[[LHS]] : complex<f32> to vector<2xf32>
//   CHECK-DAG:   %[[RV:.+]] = builtin.unrealized_conversion_cast %[[RHS]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[YRE:.+]] = spirv.CompositeExtract %[[LV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[YIM:.+]] = spirv.CompositeExtract %[[LV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[XRE:.+]] = spirv.CompositeExtract %[[RV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[XIM:.+]] = spirv.CompositeExtract %[[RV]][1 : i32] : vector<2xf32>
//       CHECK:   spirv.GL.Sqrt
//       CHECK:   spirv.GL.Atan2
//       CHECK:   spirv.GL.Log
//       CHECK:   spirv.GL.Atan2
//       CHECK:   spirv.CompositeConstruct

// -----

func.func @complex_pow(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.pow %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_pow
//  CHECK-SAME: (%[[LHS:.+]]: complex<f32>, %[[RHS:.+]]: complex<f32>)
//   CHECK-DAG:   %[[LV:.+]] = builtin.unrealized_conversion_cast %[[LHS]] : complex<f32> to vector<2xf32>
//   CHECK-DAG:   %[[RV:.+]] = builtin.unrealized_conversion_cast %[[RHS]] : complex<f32> to vector<2xf32>
//       CHECK:   %[[A:.+]] = spirv.CompositeExtract %[[LV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[B:.+]] = spirv.CompositeExtract %[[LV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[C:.+]] = spirv.CompositeExtract %[[RV]][0 : i32] : vector<2xf32>
//       CHECK:   %[[D:.+]] = spirv.CompositeExtract %[[RV]][1 : i32] : vector<2xf32>
//       CHECK:   %[[ASQ:.+]] = spirv.FMul %[[A]], %[[A]] : f32
//       CHECK:   %[[BSQ:.+]] = spirv.FMul %[[B]], %[[B]] : f32
//       CHECK:   %[[ABSSQ:.+]] = spirv.FAdd %[[ASQ]], %[[BSQ]] : f32
//       CHECK:   %[[ABS:.+]] = spirv.GL.Sqrt %[[ABSSQ]] : f32
//       CHECK:   %[[ABSTOC:.+]] = spirv.GL.Pow %[[ABS]], %[[C]] : f32
//       CHECK:   %[[ARGLHS:.+]] = spirv.GL.Atan2 %[[B]], %[[A]] : f32
//       CHECK:   %[[NEGD:.+]] = spirv.FNegate %[[D]] : f32
//       CHECK:   %[[NEGDARGLHS:.+]] = spirv.FMul %[[NEGD]], %[[ARGLHS]] : f32
//       CHECK:   %[[EXPNEGDARGLHS:.+]] = spirv.GL.Exp %[[NEGDARGLHS]] : f32
//       CHECK:   %[[COEFF:.+]] = spirv.FMul %[[ABSTOC]], %[[EXPNEGDARGLHS]] : f32
//       CHECK:   %[[LNABS:.+]] = spirv.GL.Log %[[ABS]] : f32
//       CHECK:   %[[CARGLHS:.+]] = spirv.FMul %[[C]], %[[ARGLHS]] : f32
//       CHECK:   %[[DLNABS:.+]] = spirv.FMul %[[D]], %[[LNABS]] : f32
//       CHECK:   %[[Q:.+]] = spirv.FAdd %[[CARGLHS]], %[[DLNABS]] : f32
//       CHECK:   %[[COSQ:.+]] = spirv.GL.Cos %[[Q]] : f32
//       CHECK:   %[[SINQ:.+]] = spirv.GL.Sin %[[Q]] : f32
//       CHECK:   %[[RESRE:.+]] = spirv.FMul %[[COEFF]], %[[COSQ]] : f32
//       CHECK:   %[[RESIM:.+]] = spirv.FMul %[[COEFF]], %[[SINQ]] : f32
//       CHECK:   spirv.CompositeConstruct %[[RESRE]], %[[RESIM]] : (f32, f32) -> vector<2xf32>

// -----

module attributes {
  spirv.target_env = #spirv.target_env<#spirv.vce<v1.0, [Kernel], []>, #spirv.resource_limits<>>
} {

func.func @complex_atan2_opencl(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.atan2 %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_atan2_opencl
//       CHECK:   spirv.CL.sqrt
//       CHECK:   spirv.CL.atan2
//       CHECK:   spirv.CL.log
//       CHECK:   spirv.CL.atan2
//       CHECK:   spirv.CompositeConstruct

func.func @complex_pow_opencl(%lhs: complex<f32>, %rhs: complex<f32>) -> complex<f32> {
  %0 = complex.pow %lhs, %rhs : complex<f32>
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @complex_pow_opencl
//       CHECK:   spirv.CL.sqrt
//       CHECK:   spirv.CL.pow
//       CHECK:   spirv.CL.atan2
//       CHECK:   spirv.CL.exp
//       CHECK:   spirv.CL.log

}
