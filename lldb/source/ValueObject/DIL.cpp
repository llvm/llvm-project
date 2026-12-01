//===-- DIL.cpp -----------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/ValueObject/DIL.h"
#include "lldb/ValueObject/DILEval.h"
#include "lldb/ValueObject/DILLexer.h"
#include "lldb/ValueObject/DILParser.h"
#include "lldb/ValueObject/ValueObjectConstResult.h"

namespace lldb_private::dil {

lldb::ValueObjectSP
EvaluateDILExpression(ExecutionContext exe_ctx, llvm::StringRef var_expr,
                      lldb::DynamicValueType use_dynamic, uint32_t options,
                      lldb::VariableSP &var_sp, Status &error,
                      lldb::DILMode mode,
                      SymbolContextList symbol_context_list) {
  // Lex the expression.
  auto lex_or_err = DILLexer::Create(var_expr, mode);
  if (!lex_or_err) {
    error = Status::FromError(lex_or_err.takeError());
    return ValueObjectConstResult::Create(nullptr, error.Clone());
  }

  // Parse the expression.
  auto tree_or_error =
      DILParser::Parse(exe_ctx, var_expr, std::move(*lex_or_err), use_dynamic,
                       mode, symbol_context_list);
  if (!tree_or_error) {
    error = Status::FromError(tree_or_error.takeError());
    return ValueObjectConstResult::Create(nullptr, error.Clone());
  }

  // Evaluate the parsed expression.
  Interpreter interpreter(exe_ctx, var_expr, use_dynamic, options,
                          symbol_context_list);

  auto valobj_or_error = interpreter.EvaluateTree(*tree_or_error);
  if (!valobj_or_error) {
    error = Status::FromError(valobj_or_error.takeError());
    return ValueObjectConstResult::Create(nullptr, error.Clone());
  }

  var_sp = (*valobj_or_error)->GetVariable();
  return *valobj_or_error;
}

} // namespace lldb_private::dil
