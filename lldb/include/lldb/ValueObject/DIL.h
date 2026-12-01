//===-- DIL.h ---------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_VALUEOBJECT_DIL_H
#define LLDB_VALUEOBJECT_DIL_H

#include "lldb/Target/ExecutionContext.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

namespace lldb_private::dil {

/// Evaluate a Data Inspection Language expression in the given context.
/// \see https://lldb.llvm.org/resources/dil.html
lldb::ValueObjectSP EvaluateDILExpression(ExecutionContext exe_ctx,
                                          llvm::StringRef var_expr,
                                          lldb::DynamicValueType use_dynamic,
                                          uint32_t options,
                                          lldb::VariableSP &var_sp,
                                          Status &error, lldb::DILMode mode);

} // namespace lldb_private::dil

#endif // LLDB_VALUEOBJECT_DIL_H
