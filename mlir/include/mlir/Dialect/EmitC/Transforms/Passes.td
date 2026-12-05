//===-- Passes.td - pass definition file -------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_DIALECT_EMITC_TRANSFORMS_PASSES
#define MLIR_DIALECT_EMITC_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def DeduplicateIncludesPass : Pass<"deduplicate-emitc-includes", "ModuleOp"> {
  let summary = "Remove duplicate standard includes";
  let description = [{
    Keeps the first standard `emitc.include` for each header name and removes
    later duplicates, including those in nested modules. Quoted includes are
    left unchanged. Each `emitc.file` is processed independently.

    Run this pass after EmitC conversion and before C/C++ translation. It assumes
    standard includes are idempotent translation-unit dependencies and have been
    inserted before their uses. The pass preserves the position of the first
    include and does not infer dependencies from opaque calls.
  }];
}

def FormExpressionsPass : Pass<"form-expressions"> {
  let summary = "Form C-style expressions from C-operator ops";
  let description = [{
    The pass wraps emitc ops modelling C operators in emitc.expression ops and
    then folds single-use expressions into their users where possible.
  }];
  let dependentDialects = ["emitc::EmitCDialect"];
}

def WrapFuncInClassPass : Pass<"wrap-emitc-func-in-class", "ModuleOp"> {
  let summary = "Wrap functions in classes, using arguments as fields.";
  let description = [{
    This pass transforms `emitc.func` operations into `emitc.class` operations.
    Function arguments become fields of the class, and the function body is moved
    to a new member method within the class. By default, this is `operator()()`.

    If the corresponding function argument has attributes (accessed via `argAttrs`), 
    these attributes are attached to the field operation. 
    Otherwise, the field is created without additional attributes.

    Example:
    
    ```mlir
    emitc.func @model(%input_data : !emitc.array<1xf32> {emitc.opaque = "input_tensor"}) attributes { } {
      %0 = "emitc.constant"() <{value = 0 : index}> : () -> !emitc.size_t
      %1 = subscript %input_data[%0] : (!emitc.array<1xf32>, !emitc.size_t) -> !emitc.lvalue<f32>
      return
    }
    // becomes 
    emitc.class @modelClass {
      emitc.field @input_tensor : !emitc.array<1xf32> {emitc.opaque = "input_tensor"}
      emitc.func @operator() {
        %0 = "emitc.constant"() <{value = 0 : index}> : () -> !emitc.size_t
        %1 = get_field @input_tensor : !emitc.array<1xf32>
        %2 = subscript %1[%0] : (!emitc.array<1xf32>, !emitc.size_t) -> !emitc.lvalue<f32>
        return
      }
    }
    ```
  }];
  let options = [
      Option<"funcName", "func-name", "std::string",
      /*default=*/[{"operator()"}],
      "The name of the newly generated member function with body "
      "matching the input function.">,
      Option<"classNameFormat", "class-name-format", "std::string",
      /*default=*/[{"{}Class"}],
      "Format string for the generated class name where the function name "
      "placeholder '{}' is optional.">
  ];
}

def MLGOAddReflectionMapPass : Pass<"mlgo-add-reflection-map", "ModuleOp"> {
  let summary = "Add a reflection map and a helper method to EmitC classes for runtime field lookup.";
  let description = [{
    This pass adds a `reflectionMap` field and an accompanying `getBufferForName`
    method to EmitC classes, enabling runtime lookup of class fields by name. 
    Each `reflectionMap` value pairs the field address with its size in bytes.
    Each `emitc.field` is expected to have an attribute (configured by the
    `included-field-attrs` option) that is an array containing a single string
    attribute which will be used as the reflection map key. If none of the specified
    attributes are present on the field, the field will be excluded from the
    reflection map.
    
    Example:

    ```mlir
    emitc.class @MyClass {
      emitc.field @field0 : !emitc.array<1xf32> {emitc.field_ref = ["feature0"]}
      emitc.func @execute() { ... }
    }

    Becomes:

    emitc.class @MyClass {
      emitc.field @field0 : !emitc.array<1xf32> {emitc.field_ref = ["feature0"]}
      // reflectionMap maps the string "feature0" to the address and size of @field0
      emitc.field @reflectionMap : const std::map<string, pair<char*, size_t>> = {{"feature0", {&field0, sizeof(field0)}}}
      emitc.func @getBufferForName(%name: string) -> char* {
        return reflectionMap.at(%name).first
      }
      emitc.func @execute() { ... }
    }
    ```
  }];
  let options = [
    ListOption<"includedFieldAttrs", "included-field-attrs", "std::string",
      "Attribute keys used to extract field names from a field's "
      "attribute dictionary">
  ];
}

#endif // MLIR_DIALECT_EMITC_TRANSFORMS_PASSES
