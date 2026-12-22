; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.0-vertex \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.0-geometry \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.0-hull \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.0-domain \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-raygeneration \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-intersection \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-anyhit \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-closesthit \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-miss \
; RUN:   %s 2>&1 | FileCheck %s
; RUN: not opt -S -dxil-op-lower -mtriple=dxil-pc-shadermodel6.3-callable \
; RUN:   %s 2>&1 | FileCheck %s

define i32 @quad_read_across_x(i32 %value) {
; CHECK: in function quad_read_across_x
; CHECK-SAME: Cannot create QuadOp operation: Invalid stage
  %ret = call i32 @llvm.dx.quad.read.across.x.i32(i32 %value)
  ret i32 %ret
}

define i32 @quad_read_across_y(i32 %value) {
; CHECK: in function quad_read_across_y
; CHECK-SAME: Cannot create QuadOp operation: Invalid stage
  %ret = call i32 @llvm.dx.quad.read.across.y.i32(i32 %value)
  ret i32 %ret
}

define i32 @quad_read_across_diagonal(i32 %value) {
; CHECK: in function quad_read_across_diagonal
; CHECK-SAME: Cannot create QuadOp operation: Invalid stage
  %ret = call i32 @llvm.dx.quad.read.across.diagonal.i32(i32 %value)
  ret i32 %ret
}

declare i32 @llvm.dx.quad.read.across.x.i32(i32)
declare i32 @llvm.dx.quad.read.across.y.i32(i32)
declare i32 @llvm.dx.quad.read.across.diagonal.i32(i32)
