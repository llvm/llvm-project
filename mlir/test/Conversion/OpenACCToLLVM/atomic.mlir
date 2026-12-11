// RUN: mlir-opt %s -acc-to-llvm -split-input-file | FileCheck %s

// CHECK-LABEL: llvm.func @convert_read
// CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[RMW:.*]] = llvm.atomicrmw _or %{{.*}}, %[[ZERO]] monotonic : !llvm.ptr, i32
// CHECK: llvm.store %[[RMW]], %{{.*}} : i32, !llvm.ptr

module {
  func.func @convert_read(%v: memref<i32>, %x: memref<i32>) {
    acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
    return
  }
}

// -----

// A real value read into a complex variable is the real part, with a zero
// imaginary part.

// CHECK-LABEL: llvm.func @convert_read_real_to_complex
// CHECK: %[[R2C_RMW:.*]] = llvm.atomicrmw _or %{{.*}}, %{{.*}} monotonic : !llvm.ptr, i32
// CHECK: %[[R2C_REAL:.*]] = llvm.bitcast %[[R2C_RMW]] : i32 to f32
// CHECK: %[[R2C_VPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f32, f32)>
// CHECK: %[[R2C_IMAG:.*]] = llvm.mlir.zero : f32
// CHECK: %[[R2C_UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(f32, f32)>
// CHECK: %[[R2C_WITH_REAL:.*]] = llvm.insertvalue %[[R2C_REAL]], %[[R2C_UNDEF]][0] : !llvm.struct<(f32, f32)>
// CHECK: %[[R2C_VAL:.*]] = llvm.insertvalue %[[R2C_IMAG]], %[[R2C_WITH_REAL]][1] : !llvm.struct<(f32, f32)>
// CHECK: llvm.store %[[R2C_VAL]], %[[R2C_VPTR]] : !llvm.struct<(f32, f32)>, !llvm.ptr

module {
  func.func @convert_read_real_to_complex(%v: memref<complex<f32>>, %x: memref<f32>) {
    acc.atomic.read %v = %x : memref<complex<f32>>, memref<f32>, f32
    return
  }
}

// -----

// A `complex<f64>` is accessed as an `i128`, which `atomicrmw` does not
// support, so it is read with a `cmpxchg`.

// CHECK-LABEL: llvm.func @convert_read_complex_f64
// CHECK: %[[C16_XPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f64, f64)>
// CHECK: %[[C16_ZERO:.*]] = llvm.mlir.constant(0 : i128) : i128
// CHECK: %[[C16_RES:.*]] = llvm.cmpxchg %[[C16_XPTR]], %[[C16_ZERO]], %[[C16_ZERO]] monotonic monotonic : !llvm.ptr, i128
// CHECK: %[[C16_OLD:.*]] = llvm.extractvalue %[[C16_RES]][0] : !llvm.struct<(i128, i1)>
// CHECK: %[[C16_VPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f64, f64)>
// CHECK-NEXT: llvm.store %[[C16_OLD]], %[[C16_VPTR]] : i128, !llvm.ptr

module {
  func.func @convert_read_complex_f64(%v: memref<complex<f64>>, %x: memref<complex<f64>>) {
    acc.atomic.read %v = %x : memref<complex<f64>>, memref<complex<f64>>, complex<f64>
    return
  }
}

// -----

// A `complex<f64>` read into a real variable is its real part.

// CHECK-LABEL: llvm.func @convert_read_complex_f64_to_real
// CHECK: %[[C16R_XPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f64, f64)>
// CHECK: %[[C16R_ZERO:.*]] = llvm.mlir.constant(0 : i128) : i128
// CHECK: %[[C16R_RES:.*]] = llvm.cmpxchg %[[C16R_XPTR]], %[[C16R_ZERO]], %[[C16R_ZERO]] monotonic monotonic : !llvm.ptr, i128
// CHECK: %[[C16R_OLD:.*]] = llvm.extractvalue %[[C16R_RES]][0] : !llvm.struct<(i128, i1)>
// CHECK: %[[C16R_VPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, f64
// CHECK: %[[C16R_LOW:.*]] = llvm.trunc %[[C16R_OLD]] : i128 to i64
// CHECK: %[[C16R_REAL:.*]] = llvm.bitcast %[[C16R_LOW]] : i64 to f64
// CHECK-NEXT: llvm.store %[[C16R_REAL]], %[[C16R_VPTR]] : f64, !llvm.ptr

module {
  func.func @convert_read_complex_f64_to_real(%v: memref<f64>, %x: memref<complex<f64>>) {
    acc.atomic.read %v = %x : memref<f64>, memref<complex<f64>>, complex<f64>
    return
  }
}

// -----

// A complex value read into a real variable is its real part.

// CHECK-LABEL: llvm.func @convert_read_complex_to_real
// CHECK: %[[C2R_XPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f32, f32)>
// CHECK: %[[C2R_ZERO:.*]] = llvm.mlir.constant(0 : i64) : i64
// CHECK: %[[C2R_RMW:.*]] = llvm.atomicrmw _or %[[C2R_XPTR]], %[[C2R_ZERO]] monotonic : !llvm.ptr, i64
// CHECK: %[[C2R_VPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK: %[[C2R_LOW:.*]] = llvm.trunc %[[C2R_RMW]] : i64 to i32
// CHECK: %[[C2R_REAL:.*]] = llvm.bitcast %[[C2R_LOW]] : i32 to f32
// CHECK-NEXT: llvm.store %[[C2R_REAL]], %[[C2R_VPTR]] : f32, !llvm.ptr

module {
  func.func @convert_read_complex_to_real(%v: memref<f32>, %x: memref<complex<f32>>) {
    acc.atomic.read %v = %x : memref<f32>, memref<complex<f32>>, complex<f32>
    return
  }
}

// -----

// CHECK-LABEL: llvm.func @convert_write
// CHECK: llvm.atomicrmw xchg %{{.*}}, %{{.*}} monotonic : !llvm.ptr, i32

module {
  func.func @convert_write(%x: memref<i32>, %val: i32) {
    acc.atomic.write %x = %val : memref<i32>, i32
    return
  }
}

// -----

// Normal subtraction: update argument is the LHS, so atomicrmw sub is valid.

// CHECK-LABEL: llvm.func @convert_atomic_sub_lhs
// CHECK: llvm.atomicrmw sub %{{.*}}, %{{.*}} monotonic : !llvm.ptr, i32
// CHECK-NOT: llvm.cmpxchg

module {
  func.func @convert_atomic_sub_lhs(%x: memref<i32>, %val: i32) {
    acc.atomic.update %x : memref<i32> {
    ^bb0(%arg: i32):
      %0 = arith.subi %arg, %val : i32
      acc.yield %0 : i32
    }
    return
  }
}

// -----

// Reversed subtraction: update argument is the RHS. atomicrmw sub would compute
// `*ptr - val`, which is not equivalent, so fall back to cmpxchg.

// CHECK-LABEL: llvm.func @convert_atomic_sub_rhs
// CHECK-NOT: llvm.atomicrmw sub
// CHECK: %[[LOAD:.*]] = llvm.load %{{.*}} : !llvm.ptr -> i32
// CHECK: llvm.br ^bb1(%[[LOAD]] : i32)
// CHECK: ^bb1(%[[LOOP_ARG:.*]]: i32):
// CHECK: %[[SUB:.*]] = llvm.sub %{{.*}}, %[[LOOP_ARG]]
// CHECK: %[[CMPXCHG:.*]] = llvm.cmpxchg %{{.*}}, %[[LOOP_ARG]], %[[SUB]] monotonic monotonic : !llvm.ptr, i32
// CHECK: %[[NEW_LOADED:.*]] = llvm.extractvalue %[[CMPXCHG]][0]
// CHECK: %[[OK:.*]] = llvm.extractvalue %[[CMPXCHG]][1]
// CHECK: llvm.cond_br %[[OK]], ^bb2, ^bb1(%[[NEW_LOADED]] : i32)

module {
  func.func @convert_atomic_sub_rhs(%x: memref<i32>, %val: i32) {
    acc.atomic.update %x : memref<i32> {
    ^bb0(%arg: i32):
      %0 = arith.subi %val, %arg : i32
      acc.yield %0 : i32
    }
    return
  }
}

// -----

// Test atomic update with max via cmpi/select (no direct atomicrmw mapping).

// CHECK-LABEL: llvm.func @convert_atomic_max
// CHECK: llvm.cmpxchg %{{.*}}, %{{.*}}, %{{.*}} monotonic monotonic : !llvm.ptr, i32

module {
  func.func @convert_atomic_max(%x: memref<i32>, %val: i32) {
    acc.atomic.update %x : memref<i32> {
    ^bb0(%arg: i32):
      %0 = arith.cmpi sgt, %arg, %val : i32
      %1 = arith.select %0, %arg, %val : i32
      acc.yield %1 : i32
    }
    return
  }
}

// -----

// CHECK-LABEL: llvm.func @convert_capture_rw
// CHECK: %[[XPTR:.*]] = llvm.getelementptr
// CHECK: %[[LOAD:.*]] = llvm.load %[[XPTR]] : !llvm.ptr -> i32
// CHECK: llvm.br ^bb1(%[[LOAD]] : i32)
// CHECK: ^bb1(%[[LOOP_ARG:.*]]: i32):
// CHECK: %[[MUL:.*]] = llvm.mul %[[LOOP_ARG]], %[[LOOP_ARG]] : i32
// CHECK: %{{.*}} = llvm.cmpxchg %[[XPTR]], %[[LOOP_ARG]], %[[MUL]] monotonic monotonic : !llvm.ptr, i32
// CHECK: llvm.cond_br %{{.*}}, ^bb2, ^bb1(%{{.*}} : i32)

module {
  func.func @convert_capture_rw(%v: memref<i32>, %x: memref<i32>) {
    %0 = memref.load %v[] : memref<i32>
    %1 = arith.muli %0, %0 : i32
    acc.atomic.capture {
      acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
      acc.atomic.write %x = %1 : memref<i32>, i32
    }
    return
  }
}

// -----

// CHECK-LABEL: llvm.func @convert_capture_ru
// CHECK: %[[XPTR:.*]] = llvm.getelementptr
// CHECK: %[[LOAD:.*]] = llvm.load %[[XPTR]] : !llvm.ptr -> i32
// CHECK: llvm.br ^bb1(%[[LOAD]] : i32)
// CHECK: ^bb1(%[[LOOP_ARG:.*]]: i32):
// CHECK: %[[MUL:.*]] = llvm.mul %[[LOOP_ARG]], %[[LOOP_ARG]] : i32
// CHECK: %{{.*}} = llvm.cmpxchg %[[XPTR]], %[[LOOP_ARG]], %[[MUL]] monotonic monotonic : !llvm.ptr, i32
// CHECK: llvm.cond_br %{{.*}}, ^bb2, ^bb1(%{{.*}} : i32)

module {
  func.func @convert_capture_ru(%v: memref<i32>, %x: memref<i32>) {
    %0 = memref.load %v[] : memref<i32>
    acc.atomic.capture {
      acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
      acc.atomic.update %x : memref<i32> {
      ^bb0(%arg: i32):
        %1 = arith.muli %0, %arg : i32
        acc.yield %1 : i32
      }
    }
    return
  }
}

// -----

// A simple binop capture uses atomicrmw; the read follows the update, so the
// captured value is recomputed from the old one.

// CHECK-LABEL: llvm.func @convert_capture_ur
// CHECK-NOT: llvm.cmpxchg
// CHECK: %[[OLD:.*]] = llvm.atomicrmw add %{{.*}}, %[[VAL:.*]] monotonic : !llvm.ptr, i32
// CHECK: %[[NEW:.*]] = llvm.add %[[OLD]], %[[VAL]] : i32
// CHECK: llvm.store %[[NEW]], %{{.*}} : i32, !llvm.ptr

module {
  func.func @convert_capture_ur(%v: memref<i32>, %x: memref<i32>, %val: i32) {
    acc.atomic.capture {
      acc.atomic.update %x : memref<i32> {
      ^bb0(%arg: i32):
        %0 = arith.addi %arg, %val : i32
        acc.yield %0 : i32
      }
      acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
    }
    return
  }
}

// -----

// The read precedes the update, so the old value is captured directly.

// CHECK-LABEL: llvm.func @convert_capture_ru_atomicrmw
// CHECK-NOT: llvm.cmpxchg
// CHECK: %[[OLD:.*]] = llvm.atomicrmw sub %{{.*}}, %{{.*}} monotonic : !llvm.ptr, i32
// CHECK: llvm.store %[[OLD]], %{{.*}} : i32, !llvm.ptr

module {
  func.func @convert_capture_ru_atomicrmw(%v: memref<i32>, %x: memref<i32>, %val: i32) {
    acc.atomic.capture {
      acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
      acc.atomic.update %x : memref<i32> {
      ^bb0(%arg: i32):
        %0 = arith.subi %arg, %val : i32
        acc.yield %0 : i32
      }
    }
    return
  }
}

// -----

// A complex value captured into a real variable is its real part.

// CHECK-LABEL: llvm.func @convert_capture_rw_complex_to_real
// CHECK-SAME: %[[RW_VAL:arg[0-9]+]]: !llvm.struct<(f32, f32)>)
// CHECK: %[[RW_XPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f32, f32)>
// CHECK: %[[RW_VPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK: %[[RW_INIT:.*]] = llvm.load %[[RW_XPTR]] : !llvm.ptr -> i64
// CHECK: llvm.br ^bb1(%[[RW_INIT]] : i64)
// CHECK: ^bb1(%[[RW_LOADED:.*]]: i64):
// CHECK: %[[RW_VAL_RE:.*]] = llvm.extractvalue %[[RW_VAL]][0] : !llvm.struct<(f32, f32)>
// CHECK: %[[RW_VAL_IM:.*]] = llvm.extractvalue %[[RW_VAL]][1] : !llvm.struct<(f32, f32)>
// CHECK: %[[RW_VAL_RE_INT:.*]] = llvm.bitcast %[[RW_VAL_RE]] : f32 to i32
// CHECK: %[[RW_VAL_IM_INT:.*]] = llvm.bitcast %[[RW_VAL_IM]] : f32 to i32
// CHECK: %[[RW_LOW:.*]] = llvm.zext %[[RW_VAL_RE_INT]] : i32 to i64
// CHECK: %[[RW_HIGH:.*]] = llvm.zext %[[RW_VAL_IM_INT]] : i32 to i64
// CHECK: %[[RW_SHIFT:.*]] = llvm.mlir.constant(32 : i64) : i64
// CHECK: %[[RW_HIGH_SHIFTED:.*]] = llvm.shl %[[RW_HIGH]], %[[RW_SHIFT]] : i64
// CHECK: %[[RW_NEW:.*]] = llvm.or %[[RW_HIGH_SHIFTED]], %[[RW_LOW]] : i64
// CHECK: %[[RW_RES:.*]] = llvm.cmpxchg %[[RW_XPTR]], %[[RW_LOADED]], %[[RW_NEW]] monotonic monotonic : !llvm.ptr, i64
// CHECK: %[[RW_OLD:.*]] = llvm.extractvalue %[[RW_RES]][0] : !llvm.struct<(i64, i1)>
// CHECK: %[[RW_OK:.*]] = llvm.extractvalue %[[RW_RES]][1] : !llvm.struct<(i64, i1)>
// CHECK: llvm.cond_br %[[RW_OK]], ^bb2, ^bb1(%[[RW_OLD]] : i64)
// CHECK: ^bb2:
// CHECK: %[[RW_OLD_LOW:.*]] = llvm.trunc %[[RW_OLD]] : i64 to i32
// CHECK: %[[RW_REAL:.*]] = llvm.bitcast %[[RW_OLD_LOW]] : i32 to f32
// CHECK: llvm.store %[[RW_REAL]], %[[RW_VPTR]] : f32, !llvm.ptr

module {
  func.func @convert_capture_rw_complex_to_real(%v: memref<f32>, %x: memref<complex<f32>>, %val: complex<f32>) {
    acc.atomic.capture {
      acc.atomic.read %v = %x : memref<f32>, memref<complex<f32>>, complex<f32>
      acc.atomic.write %x = %val : memref<complex<f32>>, complex<f32>
    }
    return
  }
}

// -----

// A real value captured into a complex variable is the real part, with a zero
// imaginary part. The update precedes the read, so the new value is captured.

// CHECK-LABEL: llvm.func @convert_capture_ur_real_to_complex
// CHECK-SAME: %[[UR_VAL:arg[0-9]+]]: f32)
// CHECK: %[[UR_XPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK: %[[UR_INIT:.*]] = llvm.load %[[UR_XPTR]] : !llvm.ptr -> f32
// CHECK: llvm.br ^bb1(%[[UR_INIT]] : f32)
// CHECK: ^bb1(%[[UR_LOADED:.*]]: f32):
// CHECK: %[[UR_NEW:.*]] = llvm.fmul %[[UR_LOADED]], %[[UR_VAL]] : f32
// CHECK: %[[UR_VPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f32, f32)>
// CHECK: %[[UR_NEW_INT:.*]] = llvm.bitcast %[[UR_NEW]] : f32 to i32
// CHECK: %[[UR_LOADED_INT:.*]] = llvm.bitcast %[[UR_LOADED]] : f32 to i32
// CHECK: %[[UR_RES:.*]] = llvm.cmpxchg %[[UR_XPTR]], %[[UR_LOADED_INT]], %[[UR_NEW_INT]] monotonic monotonic : !llvm.ptr, i32
// CHECK: %[[UR_OLD_INT:.*]] = llvm.extractvalue %[[UR_RES]][0] : !llvm.struct<(i32, i1)>
// CHECK: %[[UR_OK:.*]] = llvm.extractvalue %[[UR_RES]][1] : !llvm.struct<(i32, i1)>
// CHECK: %[[UR_OLD:.*]] = llvm.bitcast %[[UR_OLD_INT]] : i32 to f32
// CHECK: llvm.cond_br %[[UR_OK]], ^bb2, ^bb1(%[[UR_OLD]] : f32)
// CHECK: ^bb2:
// CHECK: %[[UR_IMAG:.*]] = llvm.mlir.zero : f32
// CHECK: %[[UR_UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(f32, f32)>
// CHECK: %[[UR_WITH_REAL:.*]] = llvm.insertvalue %[[UR_NEW]], %[[UR_UNDEF]][0] : !llvm.struct<(f32, f32)>
// CHECK: %[[UR_STORED:.*]] = llvm.insertvalue %[[UR_IMAG]], %[[UR_WITH_REAL]][1] : !llvm.struct<(f32, f32)>
// CHECK: llvm.store %[[UR_STORED]], %[[UR_VPTR]] : !llvm.struct<(f32, f32)>, !llvm.ptr

module {
  func.func @convert_capture_ur_real_to_complex(%v: memref<complex<f32>>, %x: memref<f32>, %val: f32) {
    acc.atomic.capture {
      acc.atomic.update %x : memref<f32> {
      ^bb0(%arg: f32):
        %0 = arith.mulf %arg, %val : f32
        acc.yield %0 : f32
      }
      acc.atomic.read %v = %x : memref<complex<f32>>, memref<f32>, f32
    }
    return
  }
}

// -----

// `x = x + val` is lowered to a single atomicrmw instead of a cmpxchg loop.
// The captured value is converted the same way.

// CHECK-LABEL: llvm.func @convert_capture_ru_atomicrmw_real_to_complex
// CHECK-SAME: %[[RMW_VAL:arg[0-9]+]]: f32)
// CHECK: %[[RMW_XPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK: %[[RMW_VPTR:.*]] = llvm.getelementptr %{{.*}}[%{{.*}}] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(f32, f32)>
// CHECK: %[[RMW_OLD:.*]] = llvm.atomicrmw fadd %[[RMW_XPTR]], %[[RMW_VAL]] monotonic : !llvm.ptr, f32
// CHECK: %[[RMW_IMAG:.*]] = llvm.mlir.zero : f32
// CHECK: %[[RMW_UNDEF:.*]] = llvm.mlir.undef : !llvm.struct<(f32, f32)>
// CHECK: %[[RMW_WITH_REAL:.*]] = llvm.insertvalue %[[RMW_OLD]], %[[RMW_UNDEF]][0] : !llvm.struct<(f32, f32)>
// CHECK: %[[RMW_STORED:.*]] = llvm.insertvalue %[[RMW_IMAG]], %[[RMW_WITH_REAL]][1] : !llvm.struct<(f32, f32)>
// CHECK: llvm.store %[[RMW_STORED]], %[[RMW_VPTR]] : !llvm.struct<(f32, f32)>, !llvm.ptr

module {
  func.func @convert_capture_ru_atomicrmw_real_to_complex(%v: memref<complex<f32>>, %x: memref<f32>, %val: f32) {
    acc.atomic.capture {
      acc.atomic.read %v = %x : memref<complex<f32>>, memref<f32>, f32
      acc.atomic.update %x : memref<f32> {
      ^bb0(%arg: f32):
        %0 = arith.addf %arg, %val : f32
        acc.yield %0 : f32
      }
    }
    return
  }
}

// -----

// `expr - x` is not an atomicrmw sub and must keep the cmpxchg loop.

// CHECK-LABEL: llvm.func @convert_capture_sub_rhs
// CHECK: llvm.cmpxchg

module {
  func.func @convert_capture_sub_rhs(%v: memref<i32>, %x: memref<i32>, %val: i32) {
    acc.atomic.capture {
      acc.atomic.update %x : memref<i32> {
      ^bb0(%arg: i32):
        %0 = arith.subi %val, %arg : i32
        acc.yield %0 : i32
      }
      acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
    }
    return
  }
}

// -----

// Test per-component atomicrmw for double complex (complex<f64>) atomic update.

// CHECK-LABEL: llvm.func @double_complex_atomic_add
// CHECK: %[[GEP0:.*]] = llvm.getelementptr %{{.*}}[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(f64, f64)>
// CHECK: llvm.atomicrmw fadd %[[GEP0]], %{{.*}} monotonic : !llvm.ptr, f64
// CHECK: %[[GEP1:.*]] = llvm.getelementptr %{{.*}}[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(f64, f64)>
// CHECK: llvm.atomicrmw fadd %[[GEP1]], %{{.*}} monotonic : !llvm.ptr, f64

module {
  func.func @double_complex_atomic_add(%x: memref<complex<f64>>, %val: complex<f64>) {
    %re_val = complex.re %val : complex<f64>
    %im_val = complex.im %val : complex<f64>
    acc.atomic.update %x : memref<complex<f64>> {
    ^bb0(%arg: complex<f64>):
      %re = complex.re %arg : complex<f64>
      %im = complex.im %arg : complex<f64>
      %new_re = arith.addf %re, %re_val : f64
      %new_im = arith.addf %im, %im_val : f64
      %result = complex.create %new_re, %new_im : complex<f64>
      acc.yield %result : complex<f64>
    }
    return
  }
}

// -----

// Two binops on the real lane only must not take the dual-atomicrmw path.

// CHECK-LABEL: llvm.func @double_complex_duplicate_re_lane
// CHECK-NOT: llvm.atomicrmw
// CHECK: llvm.cmpxchg

module {
  func.func @double_complex_duplicate_re_lane(%x: memref<complex<f64>>, %val: complex<f64>) {
    %re_val = complex.re %val : complex<f64>
    %im_val = complex.im %val : complex<f64>
    acc.atomic.update %x : memref<complex<f64>> {
    ^bb0(%arg: complex<f64>):
      %re = complex.re %arg : complex<f64>
      %im = complex.im %arg : complex<f64>
      %a = arith.addf %re, %re_val : f64
      %b = arith.addf %re, %im_val : f64
      %result = complex.create %a, %b : complex<f64>
      acc.yield %result : complex<f64>
    }
    return
  }
}

// -----

// There is no atomic on i1; and/or/xor are applied to the byte it occupies.

// CHECK-LABEL: llvm.func @convert_update_i1
// CHECK: %[[OR:.*]] = llvm.zext %{{.*}} : i1 to i8
// CHECK: llvm.atomicrmw _or %{{.*}}, %[[OR]] monotonic : !llvm.ptr, i8
// CHECK: %[[AND:.*]] = llvm.zext %{{.*}} : i1 to i8
// CHECK: llvm.atomicrmw _and %{{.*}}, %[[AND]] monotonic : !llvm.ptr, i8
// CHECK: %[[XOR:.*]] = llvm.zext %{{.*}} : i1 to i8
// CHECK: llvm.atomicrmw _xor %{{.*}}, %[[XOR]] monotonic : !llvm.ptr, i8

module {
  func.func @convert_update_i1(%x: memref<i1>, %val: i1) {
    acc.atomic.update %x : memref<i1> {
    ^bb0(%arg: i1):
      %0 = arith.ori %arg, %val : i1
      acc.yield %0 : i1
    }
    acc.atomic.update %x : memref<i1> {
    ^bb0(%arg: i1):
      %0 = arith.andi %arg, %val : i1
      acc.yield %0 : i1
    }
    acc.atomic.update %x : memref<i1> {
    ^bb0(%arg: i1):
      %0 = arith.xori %arg, %val : i1
      acc.yield %0 : i1
    }
    return
  }
}
