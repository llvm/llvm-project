// RUN: mlir-opt %s --pass-pipeline='builtin.module(gpu.module(gpu.func(gpu-eliminate-barriers)))' | FileCheck %s

gpu.module @kernels {
  // w a[i]; scf.if { barrier; r a[j]; barrier (removed); r a[j] }; w b[i]
  // CHECK-LABEL: gpu.func @cutoff
  gpu.func @cutoff(%input: memref<32xi32> {llvm.noalias},
                   %output: memref<32xi32> {llvm.noalias}, %cond: i1) kernel {
    %tid = gpu.thread_id x
    %c31 = arith.constant 31 : index
    %other = arith.subi %c31, %tid : index
    %value = arith.index_cast %tid : index to i32
    memref.store %value, %input[%tid] : memref<32xi32>
    // CHECK: scf.if
    // CHECK-NEXT: gpu.barrier
    // CHECK-NEXT: memref.load
    // CHECK-NEXT: memref.load
    %result = scf.if %cond -> (i32) {
      gpu.barrier
      %first = memref.load %input[%other] : memref<32xi32>
      gpu.barrier
      %second = memref.load %input[%other] : memref<32xi32>
      %sum = arith.addi %first, %second : i32
      scf.yield %sum : i32
    } else {
      scf.yield %value : i32
    }
    memref.store %result, %output[%tid] : memref<32xi32>
    gpu.return
  }

  // w g[i]; scf.if { w s[i]; barrier[s]; r s[j]; barrier[g,s]; r g[j]; w out[i] }
  // CHECK-LABEL: gpu.func @if_partial_fence
  gpu.func @if_partial_fence(
      %g: memref<32xi32, #gpu.address_space<global>> {llvm.noalias},
      %s: memref<32xi32, #gpu.address_space<workgroup>> {llvm.noalias},
      %out: memref<32xi32, #gpu.address_space<global>> {llvm.noalias},
      %cond: i1) kernel {
    %i = gpu.thread_id x
    %c31 = arith.constant 31 : index
    %j = arith.subi %c31, %i : index
    %v = arith.index_cast %i : index to i32
    memref.store %v, %g[%i] : memref<32xi32, #gpu.address_space<global>>
    // CHECK: scf.if
    // CHECK-NEXT: memref.store
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
    // CHECK-NEXT: memref.load
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>, #gpu.address_space<workgroup>]
    // CHECK-NEXT: memref.load
    scf.if %cond {
      memref.store %v, %s[%i] : memref<32xi32, #gpu.address_space<workgroup>>
      gpu.barrier memfence [#gpu.address_space<workgroup>]
      %shared = memref.load %s[%j] : memref<32xi32, #gpu.address_space<workgroup>>
      gpu.barrier memfence [#gpu.address_space<global>, #gpu.address_space<workgroup>]
      %global = memref.load %g[%j] : memref<32xi32, #gpu.address_space<global>>
      %sum = arith.addi %shared, %global : i32
      memref.store %sum, %out[%i] : memref<32xi32, #gpu.address_space<global>>
    }
    gpu.return
  }

  // w g[i]; scf.for k { w s[i,k]; barrier[s]; r s[j,k]; barrier[g]; r g[j]; w out[i,k] }
  // CHECK-LABEL: gpu.func @for_disjoint_fences
  gpu.func @for_disjoint_fences(
      %g: memref<32xi32, #gpu.address_space<global>> {llvm.noalias},
      %s: memref<32x2xi32, #gpu.address_space<workgroup>> {llvm.noalias},
      %out: memref<32x2xi32, #gpu.address_space<global>> {llvm.noalias}) kernel {
    %i = gpu.thread_id x
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c31 = arith.constant 31 : index
    %j = arith.subi %c31, %i : index
    %v = arith.index_cast %i : index to i32
    memref.store %v, %g[%i] : memref<32xi32, #gpu.address_space<global>>
    // CHECK: scf.for
    // CHECK-NEXT: memref.store
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<workgroup>]
    // CHECK-NEXT: memref.load
    // CHECK-NEXT: gpu.barrier memfence [#gpu.address_space<global>]
    // CHECK-NEXT: memref.load
    scf.for %k = %c0 to %c2 step %c1 {
      memref.store %v, %s[%i, %k] : memref<32x2xi32, #gpu.address_space<workgroup>>
      gpu.barrier memfence [#gpu.address_space<workgroup>]
      %shared = memref.load %s[%j, %k] : memref<32x2xi32, #gpu.address_space<workgroup>>
      gpu.barrier memfence [#gpu.address_space<global>]
      %global = memref.load %g[%j] : memref<32xi32, #gpu.address_space<global>>
      %sum = arith.addi %shared, %global : i32
      memref.store %sum, %out[%i, %k] : memref<32x2xi32, #gpu.address_space<global>>
    }
    gpu.return
  }

  // scf.for k { r a[k,j]; w a[k+1,i]; barrier }; the next iteration reads a[k+1]
  // CHECK-LABEL: gpu.func @for_loop_carried_conflict
  gpu.func @for_loop_carried_conflict(%a: memref<3x32xi32>) kernel {
    %i = gpu.thread_id x
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c31 = arith.constant 31 : index
    %j = arith.subi %c31, %i : index
    // CHECK: scf.for
    // CHECK-NEXT: arith.addi
    // CHECK-NEXT: memref.load
    // CHECK-NEXT: memref.store
    // CHECK-NEXT: gpu.barrier
    // CHECK-NEXT: }
    scf.for %k = %c0 to %c2 step %c1 {
      %next = arith.addi %k, %c1 : index
      %v = memref.load %a[%k, %j] : memref<3x32xi32>
      memref.store %v, %a[%next, %i] : memref<3x32xi32>
      gpu.barrier
    }
    gpu.return
  }
}
