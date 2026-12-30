//===-- Symbol.td - Symbol definitions for Offload ---------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains Offload API definitions related to the symbol handle.
//
//===----------------------------------------------------------------------===//

def ol_symbol_kind_t : Enum {
  let desc = "The kind of a symbol";
  let etors =[
    Etor<"KERNEL", "A kernel.">,
    Etor<"GLOBAL_VARIABLE", "A global variable.">,
  ];
}

def olGetSymbol : Function {
    let desc = "Get a symbol (kernel or global variable) of a program.";
    let details = [
        "`olGetSymbol` looks up the symbol named `Name` of kind `Kind` in "
        "`Program` and stores its handle in `Symbol`.",
        "Repeated calls with the same `Program`, `Name` and `Kind` return the "
        "same handle. `olIterateSymbols` passes the same handles.",
        "The symbol is owned by `Program`, must not be released by the caller, "
        "and is valid only while `Program` exists. If `Program` is destroyed, "
        "the symbol is left in an undefined state and must not be used.",
        "`olGetSymbol` is thread safe."
    ];
    let params = [
        Param<"ol_program_handle_t", "Program", "program that contains the symbol", PARAM_IN>,
        Param<"const char*", "Name", "name of the symbol", PARAM_IN>,
        Param<"ol_symbol_kind_t", "Kind", "kind of the symbol", PARAM_IN>,
        Param<"ol_symbol_handle_t*", "Symbol", "receives the handle of the symbol", PARAM_OUT>,
    ];
    let returns = [
        Return<"OL_ERRC_INVALID_ENUMERATION", [
            "`Kind` is not a valid `ol_symbol_kind_t` value"
        ]>,
        Return<"OL_ERRC_NOT_FOUND", [
            "`Program` has no symbol named `Name`"
        ]>,
        Return<"OL_ERRC_INVALID_BINARY", [
            "The program image of `Program` is malformed"
        ]>
    ];
}

def ol_symbol_iterate_cb_t : FptrTypedef {
  let desc = "User-provided callback that `olIterateSymbols` calls for each symbol.";
  let params = [
    Param<"ol_symbol_handle_t", "Symbol", "current symbol", PARAM_IN>,
    Param<"void*", "UserData", "`UserData` value passed to `olIterateSymbols`", PARAM_IN_OPTIONAL>
  ];
  let return = "bool";
}

def olIterateSymbols : Function {
    let desc = "Iterate over the symbols of a program.";
    let details = [
        "`olIterateSymbols` calls `Callback` once for each symbol of kind "
        "`Kind` in `Program`.",
        "If `Callback` returns false, the iteration stops. The call still "
        "succeeds.",
        "`Callback` receives the same handles that `olGetSymbol` returns. They "
        "are owned by `Program`, must not be released by the caller, and are "
        "valid only while `Program` exists.",
        "`Callback` must not call `olGetSymbol` or `olIterateSymbols` with "
        "`Program`.",
        "`olIterateSymbols` is thread safe."
    ];
    let params = [
        Param<"ol_program_handle_t", "Program", "program that contains the symbols", PARAM_IN>,
        Param<"ol_symbol_kind_t", "Kind", "kind of the symbols to iterate over", PARAM_IN>,
        Param<"ol_symbol_iterate_cb_t", "Callback", "function called for each symbol", PARAM_IN>,
        Param<"void*", "UserData", "opaque data pointer passed to `Callback` unchanged", PARAM_IN_OPTIONAL>
    ];
    let returns = [
      Return<"OL_ERRC_INVALID_ENUMERATION", [
        "`Kind` is not a valid `ol_symbol_kind_t` value"
      ]>,
      Return<"OL_ERRC_INVALID_BINARY", [
        "The program image of `Program` is malformed"
      ]>
    ];
}

def ol_symbol_info_t : Enum {
  let desc = "Supported symbol info.";
  let is_typed = 1;
  let etors = [
    TaggedEtor<"KIND", "ol_symbol_kind_t", "The kind of the symbol.">,
    TaggedEtor<"GLOBAL_VARIABLE_ADDRESS", "void *", "The address of the global variable in device memory.">,
    TaggedEtor<"GLOBAL_VARIABLE_HOST_ADDRESS", "const void *", "The address of the contents of the global variable in the program image. It is NULL if the variable has no contents in the image, such as a zero-initialized variable.">,
    TaggedEtor<"GLOBAL_VARIABLE_SIZE", "size_t", "The size in bytes of the global variable.">,
    TaggedEtor<"NAME", "char[]", "The name of the symbol as a NUL-terminated string. The size of the property includes the terminator and is reported by `olGetSymbolInfoSize`.">,
    TaggedEtor<"KERNEL_STATIC_BLOCK_MEM_SIZE", "uint32_t", "The size in bytes of the static per-block memory used by the kernel.">,
    TaggedEtor<"KERNEL_MAX_THREADS", "uint32_t", "The maximum number of threads per block the kernel can run with.">,
  ];
}

def olGetSymbolInfo : Function {
  let desc = "Query a property of a symbol.";
  let details = [
    "`olGetSymbolInfo` writes the value of the property `PropName` of "
    "`Symbol` to `PropValue`.",
    "`PropSize` is the size in bytes of the storage pointed to by "
    "`PropValue`. It must be at least the number of bytes that "
    "`olGetSymbolInfo` needs to store the value of `PropName`, which "
    "`olGetSymbolInfoSize` reports. A larger `PropSize` is accepted.",
    "`ol_symbol_info_t` describes each property.",
    "`olGetSymbolInfo` is thread safe."
  ];
  let params = [
    Param<"ol_symbol_handle_t", "Symbol", "symbol to query", PARAM_IN>,
    Param<"ol_symbol_info_t", "PropName", "property to retrieve", PARAM_IN>,
    Param<"size_t", "PropSize", "size in bytes of the storage pointed to by `PropValue`", PARAM_IN>,
    TypeTaggedParam<"void*", "PropValue", "receives the property value", PARAM_OUT,
      TypeInfo<"PropName" , "PropSize">>
  ];
  let returns = [
    Return<"OL_ERRC_INVALID_SIZE", [
      "`PropSize == 0`",
      "`PropSize` is smaller than the size of the result"
    ]>,
    Return<"OL_ERRC_INVALID_ENUMERATION", [
      "`PropName` is not a valid `ol_symbol_info_t` value"
    ]>,
    Return<"OL_ERRC_SYMBOL_KIND", [
      "`PropName` does not apply to the kind of `Symbol`"
    ]>
  ];
}

def olGetSymbolInfoSize : Function {
  let desc = "Query the storage size of a symbol property.";
  let details = [
    "`olGetSymbolInfoSize` writes to `PropSizeRet` the number of bytes that "
    "`olGetSymbolInfo` needs to return the property `PropName` of `Symbol`.",
    "`olGetSymbolInfoSize` is thread safe."
  ];
  let params = [
    Param<"ol_symbol_handle_t", "Symbol", "symbol to query", PARAM_IN>,
    Param<"ol_symbol_info_t", "PropName", "property to query", PARAM_IN>,
    Param<"size_t*", "PropSizeRet", "receives the required size in bytes", PARAM_OUT>
  ];
  let returns = [
    Return<"OL_ERRC_INVALID_ENUMERATION", [
      "`PropName` is not a valid `ol_symbol_info_t` value"
    ]>,
    Return<"OL_ERRC_SYMBOL_KIND", [
      "`PropName` does not apply to the kind of `Symbol`"
    ]>
  ];
}
