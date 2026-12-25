//===- Interface.cpp --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementation of the interface to be used by compilers to interact with the
// runtime. Signatures must match
// mlir/include/mlir/Dialect/OpenACC/OpenACCRuntimeFunctions.def.
//
//===----------------------------------------------------------------------===//

#include "Interface.h"
#include "RuntimeState.h"

using namespace llvm::acc::target;

EXTERN void __tgt_acc_rtl_init() { initRuntime(/*InitAllDevices=*/true); }

EXTERN void __tgt_acc_rtl_deinit() { deinitRuntime(); }

EXTERN void __tgt_acc_register_lib(__tgt_bin_desc *Desc) { registerLib(Desc); }

EXTERN void __tgt_acc_unregister_lib(__tgt_bin_desc *Desc) {
  unregisterLib(Desc);
}
