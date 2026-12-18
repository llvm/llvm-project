//===- AccCompilerAPI.td - OpenACC compiler entry points ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Symbols the compiler emits calls to.
//
//===----------------------------------------------------------------------===//

def : AccExport<"__tgt_acc_rtl_init">;
def : AccExport<"__tgt_acc_rtl_deinit">;
def : AccExport<"__tgt_acc_register_lib">;
def : AccExport<"__tgt_acc_unregister_lib">;
def : AccExport<"__acc_compiled">;
def : AccExport<"__tgt_acc_register_rpc_callback">;
def : AccExport<"__tgt_acc_declare">;
def : AccExport<"__tgt_acc_mirror_alloc">;
def : AccExport<"__tgt_acc_mirror_dealloc">;
def : AccExport<"__tgt_acc_data_update">;
def : AccExport<"__tgt_acc_copy_present_d2h">;
def : AccExport<"__tgt_acc_data_enter">;
def : AccExport<"__tgt_acc_data_exit">;
def : AccExport<"__tgt_acc_data_begin">;
def : AccExport<"__tgt_acc_data_end">;
def : AccExport<"__tgt_acc_kernel">;
def : AccExport<"__tgt_acc_alloc">;
def : AccExport<"__tgt_acc_free">;
def : AccExport<"__tgt_acc_get_deviceptr">;
def : AccExport<"__tgt_acc_set_default_async">;
def : AccExport<"__tgt_acc_set_device_num">;
def : AccExport<"__tgt_acc_set_device_type">;
def : AccExport<"__tgt_acc_wait">;
def : AccExport<"__tgt_acc_init">;
def : AccExport<"__tgt_acc_shutdown">;
def : AccExport<"acc_on_device">;
def : AccExport<"acc_memcpy_from_device">;
