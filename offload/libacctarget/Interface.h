//===-------- Interface.h ----------------------------------------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef _LIBACCTARGET_INTERFACE_H_
#define _LIBACCTARGET_INTERFACE_H_

#define EXTERN extern "C"

EXTERN void __tgt_acc_rtl_init();

EXTERN void __tgt_acc_rtl_deinit();

struct __tgt_bin_desc;

/// Register the device images in \p Desc.
EXTERN void __tgt_acc_register_lib(__tgt_bin_desc *Desc);

/// Unregister the device images in \p Desc.
EXTERN void __tgt_acc_unregister_lib(__tgt_bin_desc *Desc);

#endif // _LIBACCTARGET_INTERFACE_H_
