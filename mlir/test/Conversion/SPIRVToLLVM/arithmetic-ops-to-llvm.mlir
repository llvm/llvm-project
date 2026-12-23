// RUN: mlir-opt --convert-spirv-to-llvm %s | FileCheck %s
// RUN: mlir-opt --convert-spirv-to-llvm='allow-pattern-rollback=0' %s | FileCheck %s

//===----------------------------------------------------------------------===//
// spirv.IAdd
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @iadd_scalar
spirv.func @iadd_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: llvm.add %{{.*}}, %{{.*}} : i32
  %0 = spirv.IAdd %arg0, %arg1 : i32
  spirv.Return
}

// CHECK-LABEL: @iadd_vector
spirv.func @iadd_vector(%arg0: vector<4xi64>, %arg1: vector<4xi64>) "None" {
  // CHECK: llvm.add %{{.*}}, %{{.*}} : vector<4xi64>
  %0 = spirv.IAdd %arg0, %arg1 : vector<4xi64>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.IAddCarry
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @iaddcarry_scalar
spirv.func @iaddcarry_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: %[[O:.*]] = "llvm.intr.uadd.with.overflow"(%{{.*}}, %{{.*}}) : (i32, i32) -> !llvm.struct<(i32, i1)>
  // CHECK: %[[LOW:.*]] = llvm.extractvalue %[[O]][0] : !llvm.struct<(i32, i1)>
  // CHECK: %[[CARRY:.*]] = llvm.extractvalue %[[O]][1] : !llvm.struct<(i32, i1)>
  // CHECK: %[[CARRYEXT:.*]] = llvm.zext %[[CARRY]] : i1 to i32
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(i32, i32)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(i32, i32)>
  // CHECK: llvm.insertvalue %[[CARRYEXT]], %[[R0]][1] : !llvm.struct<(i32, i32)>
  %0 = spirv.IAddCarry %arg0, %arg1 : !spirv.struct<(i32, i32)>
  spirv.Return
}

// CHECK-LABEL: @iaddcarry_vector
spirv.func @iaddcarry_vector(%arg0: vector<2xi32>, %arg1: vector<2xi32>) "None" {
  // CHECK: %[[O:.*]] = "llvm.intr.uadd.with.overflow"(%{{.*}}, %{{.*}}) : (vector<2xi32>, vector<2xi32>) -> !llvm.struct<(vector<2xi32>, vector<2xi1>)>
  // CHECK: %[[LOW:.*]] = llvm.extractvalue %[[O]][0] : !llvm.struct<(vector<2xi32>, vector<2xi1>)>
  // CHECK: %[[CARRY:.*]] = llvm.extractvalue %[[O]][1] : !llvm.struct<(vector<2xi32>, vector<2xi1>)>
  // CHECK: %[[CARRYEXT:.*]] = llvm.zext %[[CARRY]] : vector<2xi1> to vector<2xi32>
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  // CHECK: llvm.insertvalue %[[CARRYEXT]], %[[R0]][1] : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  %0 = spirv.IAddCarry %arg0, %arg1 : !spirv.struct<(vector<2xi32>, vector<2xi32>)>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.ISub
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @isub_scalar
spirv.func @isub_scalar(%arg0: i8, %arg1: i8) "None" {
  // CHECK: llvm.sub %{{.*}}, %{{.*}} : i8
  %0 = spirv.ISub %arg0, %arg1 : i8
  spirv.Return
}

// CHECK-LABEL: @isub_vector
spirv.func @isub_vector(%arg0: vector<2xi16>, %arg1: vector<2xi16>) "None" {
  // CHECK: llvm.sub %{{.*}}, %{{.*}} : vector<2xi16>
  %0 = spirv.ISub %arg0, %arg1 : vector<2xi16>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.ISubBorrow
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @isubborrow_scalar
spirv.func @isubborrow_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: %[[O:.*]] = "llvm.intr.usub.with.overflow"(%{{.*}}, %{{.*}}) : (i32, i32) -> !llvm.struct<(i32, i1)>
  // CHECK: %[[LOW:.*]] = llvm.extractvalue %[[O]][0] : !llvm.struct<(i32, i1)>
  // CHECK: %[[BORROW:.*]] = llvm.extractvalue %[[O]][1] : !llvm.struct<(i32, i1)>
  // CHECK: %[[BORROWEXT:.*]] = llvm.zext %[[BORROW]] : i1 to i32
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(i32, i32)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(i32, i32)>
  // CHECK: llvm.insertvalue %[[BORROWEXT]], %[[R0]][1] : !llvm.struct<(i32, i32)>
  %0 = spirv.ISubBorrow %arg0, %arg1 : !spirv.struct<(i32, i32)>
  spirv.Return
}

// CHECK-LABEL: @isubborrow_vector
spirv.func @isubborrow_vector(%arg0: vector<2xi32>, %arg1: vector<2xi32>) "None" {
  // CHECK: %[[O:.*]] = "llvm.intr.usub.with.overflow"(%{{.*}}, %{{.*}}) : (vector<2xi32>, vector<2xi32>) -> !llvm.struct<(vector<2xi32>, vector<2xi1>)>
  // CHECK: %[[LOW:.*]] = llvm.extractvalue %[[O]][0] : !llvm.struct<(vector<2xi32>, vector<2xi1>)>
  // CHECK: %[[BORROW:.*]] = llvm.extractvalue %[[O]][1] : !llvm.struct<(vector<2xi32>, vector<2xi1>)>
  // CHECK: %[[BORROWEXT:.*]] = llvm.zext %[[BORROW]] : vector<2xi1> to vector<2xi32>
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  // CHECK: llvm.insertvalue %[[BORROWEXT]], %[[R0]][1] : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  %0 = spirv.ISubBorrow %arg0, %arg1 : !spirv.struct<(vector<2xi32>, vector<2xi32>)>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.IMul
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @imul_scalar
spirv.func @imul_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: llvm.mul %{{.*}}, %{{.*}} : i32
  %0 = spirv.IMul %arg0, %arg1 : i32
  spirv.Return
}

// CHECK-LABEL: @imul_vector
spirv.func @imul_vector(%arg0: vector<3xi32>, %arg1: vector<3xi32>) "None" {
  // CHECK: llvm.mul %{{.*}}, %{{.*}} : vector<3xi32>
  %0 = spirv.IMul %arg0, %arg1 : vector<3xi32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.SMulExtended
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @smulextended_scalar
spirv.func @smulextended_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: %[[LHS:.*]] = llvm.sext %{{.*}} : i32 to i64
  // CHECK: %[[RHS:.*]] = llvm.sext %{{.*}} : i32 to i64
  // CHECK: %[[MUL:.*]] = llvm.mul %[[LHS]], %[[RHS]] : i64
  // CHECK: %[[LOW:.*]] = llvm.trunc %[[MUL]] : i64 to i32
  // CHECK: %[[C32:.*]] = llvm.mlir.constant(32 : i64) : i64
  // CHECK: %[[SHR:.*]] = llvm.lshr %[[MUL]], %[[C32]] : i64
  // CHECK: %[[HIGH:.*]] = llvm.trunc %[[SHR]] : i64 to i32
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(i32, i32)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(i32, i32)>
  // CHECK: llvm.insertvalue %[[HIGH]], %[[R0]][1] : !llvm.struct<(i32, i32)>
  %0 = spirv.SMulExtended %arg0, %arg1 : !spirv.struct<(i32, i32)>
  spirv.Return
}

// CHECK-LABEL: @smulextended_vector
spirv.func @smulextended_vector(%arg0: vector<2xi16>, %arg1: vector<2xi16>) "None" {
  // CHECK: %[[LHS:.*]] = llvm.sext %{{.*}} : vector<2xi16> to vector<2xi32>
  // CHECK: %[[RHS:.*]] = llvm.sext %{{.*}} : vector<2xi16> to vector<2xi32>
  // CHECK: %[[MUL:.*]] = llvm.mul %[[LHS]], %[[RHS]] : vector<2xi32>
  // CHECK: %[[LOW:.*]] = llvm.trunc %[[MUL]] : vector<2xi32> to vector<2xi16>
  // CHECK: %[[C16:.*]] = llvm.mlir.constant(dense<16> : vector<2xi32>) : vector<2xi32>
  // CHECK: %[[SHR:.*]] = llvm.lshr %[[MUL]], %[[C16]] : vector<2xi32>
  // CHECK: %[[HIGH:.*]] = llvm.trunc %[[SHR]] : vector<2xi32> to vector<2xi16>
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(vector<2xi16>, vector<2xi16>)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(vector<2xi16>, vector<2xi16>)>
  // CHECK: llvm.insertvalue %[[HIGH]], %[[R0]][1] : !llvm.struct<(vector<2xi16>, vector<2xi16>)>
  %0 = spirv.SMulExtended %arg0, %arg1 : !spirv.struct<(vector<2xi16>, vector<2xi16>)>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.UMulExtended
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @umulextended_scalar
spirv.func @umulextended_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: %[[LHS:.*]] = llvm.zext %{{.*}} : i32 to i64
  // CHECK: %[[RHS:.*]] = llvm.zext %{{.*}} : i32 to i64
  // CHECK: %[[MUL:.*]] = llvm.mul %[[LHS]], %[[RHS]] : i64
  // CHECK: %[[LOW:.*]] = llvm.trunc %[[MUL]] : i64 to i32
  // CHECK: %[[C32:.*]] = llvm.mlir.constant(32 : i64) : i64
  // CHECK: %[[SHR:.*]] = llvm.lshr %[[MUL]], %[[C32]] : i64
  // CHECK: %[[HIGH:.*]] = llvm.trunc %[[SHR]] : i64 to i32
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(i32, i32)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(i32, i32)>
  // CHECK: llvm.insertvalue %[[HIGH]], %[[R0]][1] : !llvm.struct<(i32, i32)>
  %0 = spirv.UMulExtended %arg0, %arg1 : !spirv.struct<(i32, i32)>
  spirv.Return
}

// CHECK-LABEL: @umulextended_vector
spirv.func @umulextended_vector(%arg0: vector<2xi32>, %arg1: vector<2xi32>) "None" {
  // CHECK: %[[LHS:.*]] = llvm.zext %{{.*}} : vector<2xi32> to vector<2xi64>
  // CHECK: %[[RHS:.*]] = llvm.zext %{{.*}} : vector<2xi32> to vector<2xi64>
  // CHECK: %[[MUL:.*]] = llvm.mul %[[LHS]], %[[RHS]] : vector<2xi64>
  // CHECK: %[[LOW:.*]] = llvm.trunc %[[MUL]] : vector<2xi64> to vector<2xi32>
  // CHECK: %[[C32:.*]] = llvm.mlir.constant(dense<32> : vector<2xi64>) : vector<2xi64>
  // CHECK: %[[SHR:.*]] = llvm.lshr %[[MUL]], %[[C32]] : vector<2xi64>
  // CHECK: %[[HIGH:.*]] = llvm.trunc %[[SHR]] : vector<2xi64> to vector<2xi32>
  // CHECK: %[[UNDEF:.*]] = llvm.mlir.poison : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  // CHECK: %[[R0:.*]] = llvm.insertvalue %[[LOW]], %[[UNDEF]][0] : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  // CHECK: llvm.insertvalue %[[HIGH]], %[[R0]][1] : !llvm.struct<(vector<2xi32>, vector<2xi32>)>
  %0 = spirv.UMulExtended %arg0, %arg1 : !spirv.struct<(vector<2xi32>, vector<2xi32>)>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FAdd
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @fadd_scalar
spirv.func @fadd_scalar(%arg0: f16, %arg1: f16) "None" {
  // CHECK: llvm.fadd %{{.*}}, %{{.*}} : f16
  %0 = spirv.FAdd %arg0, %arg1 : f16
  spirv.Return
}

// CHECK-LABEL: @fadd_vector
spirv.func @fadd_vector(%arg0: vector<4xf32>, %arg1: vector<4xf32>) "None" {
  // CHECK: llvm.fadd %{{.*}}, %{{.*}} : vector<4xf32>
  %0 = spirv.FAdd %arg0, %arg1 : vector<4xf32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FSub
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @fsub_scalar
spirv.func @fsub_scalar(%arg0: f32, %arg1: f32) "None" {
  // CHECK: llvm.fsub %{{.*}}, %{{.*}} : f32
  %0 = spirv.FSub %arg0, %arg1 : f32
  spirv.Return
}

// CHECK-LABEL: @fsub_vector
spirv.func @fsub_vector(%arg0: vector<2xf32>, %arg1: vector<2xf32>) "None" {
  // CHECK: llvm.fsub %{{.*}}, %{{.*}} : vector<2xf32>
  %0 = spirv.FSub %arg0, %arg1 : vector<2xf32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FDiv
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @fdiv_scalar
spirv.func @fdiv_scalar(%arg0: f32, %arg1: f32) "None" {
  // CHECK: llvm.fdiv %{{.*}}, %{{.*}} : f32
  %0 = spirv.FDiv %arg0, %arg1 : f32
  spirv.Return
}

// CHECK-LABEL: @fdiv_vector
spirv.func @fdiv_vector(%arg0: vector<3xf64>, %arg1: vector<3xf64>) "None" {
  // CHECK: llvm.fdiv %{{.*}}, %{{.*}} : vector<3xf64>
  %0 = spirv.FDiv %arg0, %arg1 : vector<3xf64>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FMul
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @fmul_scalar
spirv.func @fmul_scalar(%arg0: f32, %arg1: f32) "None" {
  // CHECK: llvm.fmul %{{.*}}, %{{.*}} : f32
  %0 = spirv.FMul %arg0, %arg1 : f32
  spirv.Return
}

// CHECK-LABEL: @fmul_vector
spirv.func @fmul_vector(%arg0: vector<2xf32>, %arg1: vector<2xf32>) "None" {
  // CHECK: llvm.fmul %{{.*}}, %{{.*}} : vector<2xf32>
  %0 = spirv.FMul %arg0, %arg1 : vector<2xf32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FRem
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @frem_scalar
spirv.func @frem_scalar(%arg0: f32, %arg1: f32) "None" {
  // CHECK: llvm.frem %{{.*}}, %{{.*}} : f32
  %0 = spirv.FRem %arg0, %arg1 : f32
  spirv.Return
}

// CHECK-LABEL: @frem_vector
spirv.func @frem_vector(%arg0: vector<3xf64>, %arg1: vector<3xf64>) "None" {
  // CHECK: llvm.frem %{{.*}}, %{{.*}} : vector<3xf64>
  %0 = spirv.FRem %arg0, %arg1 : vector<3xf64>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FNegate
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @fneg_scalar
spirv.func @fneg_scalar(%arg: f64) "None" {
  // CHECK: llvm.fneg %{{.*}} : f64
  %0 = spirv.FNegate %arg : f64
  spirv.Return
}

// CHECK-LABEL: @fneg_vector
spirv.func @fneg_vector(%arg: vector<2xf32>) "None" {
  // CHECK: llvm.fneg %{{.*}} : vector<2xf32>
  %0 = spirv.FNegate %arg : vector<2xf32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.UDiv
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @udiv_scalar
spirv.func @udiv_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: llvm.udiv %{{.*}}, %{{.*}} : i32
  %0 = spirv.UDiv %arg0, %arg1 : i32
  spirv.Return
}

// CHECK-LABEL: @udiv_vector
spirv.func @udiv_vector(%arg0: vector<3xi64>, %arg1: vector<3xi64>) "None" {
  // CHECK: llvm.udiv %{{.*}}, %{{.*}} : vector<3xi64>
  %0 = spirv.UDiv %arg0, %arg1 : vector<3xi64>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.UMod
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @umod_scalar
spirv.func @umod_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: llvm.urem %{{.*}}, %{{.*}} : i32
  %0 = spirv.UMod %arg0, %arg1 : i32
  spirv.Return
}

// CHECK-LABEL: @umod_vector
spirv.func @umod_vector(%arg0: vector<3xi64>, %arg1: vector<3xi64>) "None" {
  // CHECK: llvm.urem %{{.*}}, %{{.*}} : vector<3xi64>
  %0 = spirv.UMod %arg0, %arg1 : vector<3xi64>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.SDiv
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @sdiv_scalar
spirv.func @sdiv_scalar(%arg0: i16, %arg1: i16) "None" {
  // CHECK: llvm.sdiv %{{.*}}, %{{.*}} : i16
  %0 = spirv.SDiv %arg0, %arg1 : i16
  spirv.Return
}

// CHECK-LABEL: @sdiv_vector
spirv.func @sdiv_vector(%arg0: vector<2xi64>, %arg1: vector<2xi64>) "None" {
  // CHECK: llvm.sdiv %{{.*}}, %{{.*}} : vector<2xi64>
  %0 = spirv.SDiv %arg0, %arg1 : vector<2xi64>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.SRem
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @srem_scalar
spirv.func @srem_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: llvm.srem %{{.*}}, %{{.*}} : i32
  %0 = spirv.SRem %arg0, %arg1 : i32
  spirv.Return
}

// CHECK-LABEL: @srem_vector
spirv.func @srem_vector(%arg0: vector<4xi32>, %arg1: vector<4xi32>) "None" {
  // CHECK: llvm.srem %{{.*}}, %{{.*}} : vector<4xi32>
  %0 = spirv.SRem %arg0, %arg1 : vector<4xi32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.FMod
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @fmod_scalar
spirv.func @fmod_scalar(%arg0: f32, %arg1: f32) "None" {
  // CHECK: %[[DIV:.*]] = llvm.fdiv %{{.*}}, %{{.*}} : f32
  // CHECK: %[[FLOOR:.*]] = llvm.intr.floor(%[[DIV]]) : (f32) -> f32
  // CHECK: %[[MUL:.*]] = llvm.fmul %{{.*}}, %[[FLOOR]] : f32
  // CHECK: llvm.fsub %{{.*}}, %[[MUL]] : f32
  %0 = spirv.FMod %arg0, %arg1 : f32
  spirv.Return
}

// CHECK-LABEL: @fmod_vector
spirv.func @fmod_vector(%arg0: vector<4xf32>, %arg1: vector<4xf32>) "None" {
  // CHECK: %[[DIV:.*]] = llvm.fdiv %{{.*}}, %{{.*}} : vector<4xf32>
  // CHECK: %[[FLOOR:.*]] = llvm.intr.floor(%[[DIV]]) : (vector<4xf32>) -> vector<4xf32>
  // CHECK: %[[MUL:.*]] = llvm.fmul %{{.*}}, %[[FLOOR]] : vector<4xf32>
  // CHECK: llvm.fsub %{{.*}}, %[[MUL]] : vector<4xf32>
  %0 = spirv.FMod %arg0, %arg1 : vector<4xf32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.SMod
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @smod_scalar
spirv.func @smod_scalar(%arg0: i32, %arg1: i32) "None" {
  // CHECK: %[[REM:.*]] = llvm.srem %{{.*}}, %{{.*}} : i32
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[NZ:.*]] = llvm.icmp "ne" %[[REM]], %[[ZERO]] : i32
  // CHECK: %[[RNEG:.*]] = llvm.icmp "slt" %[[REM]], %[[ZERO]] : i32
  // CHECK: %[[DNEG:.*]] = llvm.icmp "slt" %{{.*}}, %[[ZERO]] : i32
  // CHECK: %[[XOR:.*]] = llvm.xor %[[RNEG]], %[[DNEG]] : i1
  // CHECK: %[[ADJ:.*]] = llvm.and %[[NZ]], %[[XOR]] : i1
  // CHECK: %[[ADD:.*]] = llvm.add %[[REM]], %{{.*}} : i32
  // CHECK: llvm.select %[[ADJ]], %[[ADD]], %[[REM]] : i1, i32
  %0 = spirv.SMod %arg0, %arg1 : i32
  spirv.Return
}

// CHECK-LABEL: @smod_vector
spirv.func @smod_vector(%arg0: vector<4xi32>, %arg1: vector<4xi32>) "None" {
  // CHECK: %[[REM:.*]] = llvm.srem %{{.*}}, %{{.*}} : vector<4xi32>
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(dense<0> : vector<4xi32>) : vector<4xi32>
  // CHECK: %[[NZ:.*]] = llvm.icmp "ne" %[[REM]], %[[ZERO]] : vector<4xi32>
  // CHECK: %[[ADD:.*]] = llvm.add %[[REM]], %{{.*}} : vector<4xi32>
  // CHECK: llvm.select %{{.*}}, %[[ADD]], %[[REM]] : vector<4xi1>, vector<4xi32>
  %0 = spirv.SMod %arg0, %arg1 : vector<4xi32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.VectorTimesScalar
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @vector_times_scalar
//  CHECK-SAME: %[[VECTOR:.*]]: vector<4xf32>, %[[SCALAR:.*]]: f32
spirv.func @vector_times_scalar(%vector: vector<4xf32>, %scalar: f32) "None" {
  // CHECK: %[[BCAST0:.*]] = llvm.mlir.poison : vector<4xf32>
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: %[[BCAST1:.*]] = llvm.insertelement %[[SCALAR]], %[[BCAST0]][%[[ZERO]] : i32] : vector<4xf32>
  // CHECK: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK: %[[BCAST2:.*]] = llvm.insertelement %[[SCALAR]], %[[BCAST1]][%[[ONE]] : i32] : vector<4xf32>
  // CHECK: %[[TWO:.*]] = llvm.mlir.constant(2 : i32) : i32
  // CHECK: %[[BCAST3:.*]] = llvm.insertelement %[[SCALAR]], %[[BCAST2]][%[[TWO]] : i32] : vector<4xf32>
  // CHECK: %[[THREE:.*]] = llvm.mlir.constant(3 : i32) : i32
  // CHECK: %[[BCAST4:.*]] = llvm.insertelement %[[SCALAR]], %[[BCAST3]][%[[THREE]] : i32] : vector<4xf32>
  // CHECK: llvm.fmul %[[VECTOR]], %[[BCAST4]] : vector<4xf32>
  %0 = spirv.VectorTimesScalar %vector, %scalar : (vector<4xf32>, f32) -> vector<4xf32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.Dot
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @dot
//  CHECK-SAME: %[[A:.*]]: vector<4xf32>, %[[B:.*]]: vector<4xf32>
spirv.func @dot(%a: vector<4xf32>, %b: vector<4xf32>) "None" {
  // CHECK: %[[MUL:.*]] = llvm.fmul %[[A]], %[[B]] : vector<4xf32>
  // CHECK: %[[START:.*]] = llvm.mlir.constant(-0.000000e+00 : f32) : f32
  // CHECK: llvm.intr.vector.reduce.fadd(%[[START]], %[[MUL]]) : (f32, vector<4xf32>) -> f32
  %0 = spirv.Dot %a, %b : vector<4xf32> -> f32
  spirv.Return
}

//===----------------------------------------------------------------------===//
// spirv.SNegate
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @snegate_scalar
spirv.func @snegate_scalar(%arg0: i32) "None" {
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: llvm.sub %[[ZERO]], %{{.*}} : i32
  %0 = spirv.SNegate %arg0 : i32
  spirv.Return
}

// CHECK-LABEL: @snegate_vector
spirv.func @snegate_vector(%arg0: vector<4xi32>) "None" {
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(dense<0> : vector<4xi32>) : vector<4xi32>
  // CHECK: llvm.sub %[[ZERO]], %{{.*}} : vector<4xi32>
  %0 = spirv.SNegate %arg0 : vector<4xi32>
  spirv.Return
}

// CHECK-LABEL: @snegate_signed_scalar
spirv.func @snegate_signed_scalar(%arg0: si32) "None" {
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
  // CHECK: llvm.sub %[[ZERO]], %{{.*}} : i32
  %0 = spirv.SNegate %arg0 : si32
  spirv.Return
}

// CHECK-LABEL: @snegate_unsigned_vector
spirv.func @snegate_unsigned_vector(%arg0: vector<4xui32>) "None" {
  // CHECK: %[[ZERO:.*]] = llvm.mlir.constant(dense<0> : vector<4xi32>) : vector<4xi32>
  // CHECK: llvm.sub %[[ZERO]], %{{.*}} : vector<4xi32>
  %0 = spirv.SNegate %arg0 : vector<4xui32>
  spirv.Return
}

//===----------------------------------------------------------------------===//
// NoSignedWrap, NoUnsignedWrap and FPFastMathMode decorations
//===----------------------------------------------------------------------===//

// CHECK-LABEL: @integer_wrap_flags
spirv.func @integer_wrap_flags(%arg0: i32, %arg1: vector<2xi64>, %arg2: vector<2xi64>) "None" {
  // CHECK: llvm.add %{{.*}}, %{{.*}} overflow<nsw, nuw> : i32
  %0 = spirv.IAdd %arg0, %arg0 {no_signed_wrap, no_unsigned_wrap} : i32
  // CHECK: llvm.sub %{{.*}}, %{{.*}} overflow<nuw> : vector<2xi64>
  %1 = spirv.ISub %arg1, %arg2 {no_unsigned_wrap} : vector<2xi64>
  // CHECK: llvm.mul %{{.*}}, %{{.*}} overflow<nsw> : i32
  %2 = spirv.IMul %arg0, %arg0 {no_signed_wrap} : i32
  // CHECK: llvm.sub %{{.*}}, %{{.*}} overflow<nsw> : i32
  %3 = spirv.SNegate %arg0 {no_signed_wrap} : i32
  // CHECK: llvm.add %{{.*}}, %{{.*}} overflow<nsw, nuw> : i32
  %4 = spirv.IAdd %arg0, %arg0 {no_unsigned_wrap, overflowFlags = #llvm.overflow<nsw>} : i32
  spirv.Return
}

// CHECK-LABEL: @fast_math_flags
spirv.func @fast_math_flags(%arg0: f32, %arg1: vector<4xf32>) "None" {
  // CHECK: llvm.fdiv %{{.*}}, %{{.*}} fastmath<nnan, ninf, nsz, arcp> : vector<4xf32>
  %0 = spirv.FDiv %arg1, %arg1 {fp_fast_math_mode = #spirv.fastmath_mode<NotNaN|NotInf|NSZ|AllowRecip>} : vector<4xf32>
  // CHECK: llvm.fmul %{{.*}}, %{{.*}} fastmath<fast> : f32
  %1 = spirv.FMul %arg0, %arg0 {fp_fast_math_mode = #spirv.fastmath_mode<Fast>} : f32
  // CHECK: llvm.fneg %{{.*}} fastmath<contract, reassoc> : f32
  %2 = spirv.FNegate %arg0 {fp_fast_math_mode = #spirv.fastmath_mode<AllowContract|AllowReassoc|AllowTransform>} : f32
  // CHECK: llvm.fmul %{{.*}}, %{{.*}} fastmath<nsz> : vector<4xf32>
  %3 = spirv.VectorTimesScalar %arg1, %arg0 {fp_fast_math_mode = #spirv.fastmath_mode<NSZ>} : (vector<4xf32>, f32) -> vector<4xf32>
  // CHECK: llvm.fadd %{{.*}}, %{{.*}} fastmath<nsz> : f32
  %4 = spirv.FAdd %arg0, %arg0 {fp_fast_math_mode = #spirv.fastmath_mode<NSZ|AllowReassoc>} : f32
  // CHECK: llvm.fadd %{{.*}}, %{{.*}} fastmath<nnan, nsz> : f32
  %5 = spirv.FAdd %arg0, %arg0 {fastmathFlags = #llvm.fastmath<nnan>, fp_fast_math_mode = #spirv.fastmath_mode<NSZ>} : f32
  spirv.Return
}
