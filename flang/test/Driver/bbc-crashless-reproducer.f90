! RUN: rm -rf %t && mkdir %t
! RUN: bbc -emit-fir --mlir-generate-reproducer=%t/run.mlir -o %t/output.mlir %s
! RUN: FileCheck %s --check-prefix=VERIFY < %t/run.mlir
! RUN: FileCheck %s --check-prefix=LOWER < %t/run.mlir.1
! RUN: fir-opt %t/run.mlir -run-reproducer -o %t/verified.mlir
! RUN: fir-opt %t/run.mlir.1 -run-reproducer | FileCheck %s --check-prefix=REPLAY

! VERIFY: pipeline: "builtin.module(flang-verify)"
! LOWER: pipeline: "builtin.module(flang-verify,
! REPLAY: func.func @_QPexample
subroutine example()
end subroutine
