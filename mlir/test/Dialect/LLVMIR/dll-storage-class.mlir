// RUN: mlir-opt -split-input-file -verify-diagnostics %s | FileCheck %s

// CHECK: llvm.mlir.global external dllimport @imp_var() {addr_space = 0 : i32} : i32
llvm.mlir.global external dllimport @imp_var() : i32

// CHECK: llvm.mlir.global extern_weak dllimport @imp_weak_var() {addr_space = 0 : i32} : i32
llvm.mlir.global extern_weak dllimport @imp_weak_var() : i32

// CHECK: llvm.mlir.global available_externally dllimport constant @imp_avail_var(42 : i32) {addr_space = 0 : i32} : i32
llvm.mlir.global available_externally dllimport constant @imp_avail_var(42 : i32) : i32

// CHECK: llvm.mlir.global external dllexport @exp_var(42 : i32) {addr_space = 0 : i32, dso_local} : i32
llvm.mlir.global external dllexport @exp_var(42 : i32) {dso_local} : i32

// CHECK: llvm.mlir.global external protected dllexport @exp_prot_var(1 : i32) {addr_space = 0 : i32} : i32
llvm.mlir.global external protected dllexport @exp_prot_var(1 : i32) : i32

// CHECK: llvm.mlir.alias external dllexport @exp_alias {dso_local} : i32
llvm.mlir.alias external dllexport @exp_alias {dso_local} : i32 {
  %0 = llvm.mlir.addressof @exp_var : !llvm.ptr
  llvm.return %0 : !llvm.ptr
}

// CHECK: llvm.func dllimport @imp_fn()
llvm.func dllimport @imp_fn()

// CHECK: llvm.func extern_weak dllimport @imp_weak_fn()
llvm.func extern_weak dllimport @imp_weak_fn()

// CHECK: llvm.func available_externally dllimport @imp_avail_fn()
llvm.func available_externally dllimport @imp_avail_fn() {
  llvm.return
}

// CHECK: llvm.func dllexport @exp_fn() attributes {dso_local}
llvm.func dllexport @exp_fn() attributes {dso_local} {
  llvm.return
}

// CHECK: llvm.func protected dllexport @exp_prot_fn()
llvm.func protected dllexport @exp_prot_fn() {
  llvm.return
}

// -----

// expected-error@+1 {{local linkage cannot have 'dllexport' storage class}}
llvm.mlir.global internal dllexport @local_exp(1 : i32) : i32

// -----

// expected-error@+1 {{local linkage cannot have 'dllimport' storage class}}
llvm.func internal dllimport @local_imp()

// -----

// expected-error@+1 {{'dllexport' symbol cannot have hidden visibility}}
llvm.mlir.global external hidden dllexport @hidden_exp(1 : i32) : i32

// -----

// expected-error@+1 {{'dllimport' symbol must have default visibility}}
llvm.func protected dllimport @prot_imp()

// -----

// expected-error@+1 {{'dllimport' symbol cannot be dso_local}}
llvm.mlir.global external dllimport @dso_local_imp() {dso_local} : i32

// -----

// expected-error@+1 {{'dllimport' symbol must be an external declaration or have 'available_externally' linkage}}
llvm.mlir.global external dllimport @defined_imp(1 : i32) : i32

// -----

// expected-error@+1 {{'dllimport' symbol must be an external declaration or have 'available_externally' linkage}}
llvm.func linkonce_odr dllimport @linkonce_imp() {
  llvm.return
}

// -----

llvm.mlir.global external @target(1 : i32) : i32
// expected-error@+1 {{'dllimport' symbol must be an external declaration or have 'available_externally' linkage}}
llvm.mlir.alias external dllimport @imp_alias : i32 {
  %0 = llvm.mlir.addressof @target : !llvm.ptr
  llvm.return %0 : !llvm.ptr
}
