# LLDB-DAP Extensions

lldb-dap implements the
[Debug Adapter Protocol](https://microsoft.github.io/debug-adapter-protocol/specification)
(DAP). This page specifies what lldb-dap adds to the protocol, such as new requests and additional fields in protocol types.

## Naming rules

- The `command` field of an extension request must have the `__lldb_` prefix
  (e.g. `__lldb_moduleSymbols`).
- The `event` field of an extension event must have the `__lldb_` prefix.
- An extension field on an official
  [DAP type](https://microsoft.github.io/debug-adapter-protocol/specification#Types)
  must have the `$__lldb_` prefix (e.g. `$__lldb_version` on `Capabilities`).
- A field of an extension type **must not have** a prefix. Extension types are the
  arguments, response body and event body of an extension request or event,
  and the types they use (e.g. `startIndex` on `ModuleSymbolsArguments`).

## Summary

:::{table}
:width: 100%

| Request                                 | Added in |
| --------------------------------------- | -------- |
| [compileUnits](#compileunits-request)   | LLDB 11  |
| [moduleSymbols](#modulesymbols-request) | LLDB 22  |

:::

## Custom Requests

### CompileUnits Request

:::{versionadded} 11
:::

The request is sent from the client to the debug adapter to list the compile
units of a module. Use it with `compileUnitId` of a [`StackFrame`](#stackframe)
and the `id` of a [`Module`](#module).

```typescript
interface CompileUnitsRequest extends Request {
  command: "compileUnits";

  arguments: CompileUnitsArguments;
}

interface CompileUnitsArguments {
  /**
   * The UUID of the module.
   */
  moduleId: string;

  /**
   * The compile units to return. If empty or omitted, all compile units of
   * the module are returned.
   * @format uint32
   * @since LLDB 24
   */
  compileUnitIds?: number[];
}

interface CompileUnitsResponse extends Response {
  body: {
    compileUnits: CompileUnit[];
  };
}

interface CompileUnit {
  /**
   * The ID of the compile unit, unique within its module.
   * @format uint32
   * @since LLDB 24
   */
  id: number;

  /**
   * The path of the compile unit.
   */
  compileUnitPath: string;

  /**
   * The language of the compile unit, with its version where known, for
   * example `c11` or `c++17`. Omitted if the language is unknown.
   */
  language?: string;

  /**
   * True if the compile unit was compiled with optimization, false if it
   * was unoptimized or unknown. Optional so a debugger can omit it when
   * unknown, in which case clients should treat it as unknown.
   */
  isOptimized?: boolean;
}
```

### ModuleSymbols Request

:::{versionadded} 22
:::

The request is sent from the client to the debug adapter to list the symbols of
a module. It is only available if the capability `supportsModuleSymbolsRequest`
is true.

```typescript
interface ModuleSymbolsRequest extends Request {
  command: "__lldb_moduleSymbols";

  arguments: ModuleSymbolsArguments;
}

interface ModuleSymbolsArguments {
  /**
   * The UUID of the module.
   */
  moduleId: string;

  /**
   * The name of the module.
   */
  moduleName: string;

  /**
   * The index of the first symbol to return. If omitted, starts at 0.
   * @format uint32
   */
  startIndex?: number;

  /**
   * The number of symbols to return. If count is missing or 0, all symbols
   * are returned.
   * @format uint32
   */
  count?: number;
}

interface ModuleSymbolsResponse extends Response {
  body: {
    /**
     * All symbols or range of symbols.
     */
    symbols: Symbol[];
  };
}

interface Symbol {
  /**
   * The ID of the symbol.
   * @format uint32
   */
  id: number;

  /**
   * The name of the symbol.
   */
  name: string;

  /**
   * The size of the symbol in bytes.
   * @format uint64
   */
  size: number;

  /**
   * The symbol has debug information.
   */
  isDebug: boolean;

  /**
   * The symbol was synthesized by the debugger.
   */
  isSynthetic: boolean;

  /**
   * The symbol is visible outside of its module.
   */
  isExternal: boolean;

  /**
   * The `lldb::SymbolType`, e.g. 'Code', 'Trampoline', 'Data'.
   */
  type: string;

  /**
   * The address of the symbol in the module file.
   * @format uint64
   */
  fileAddress: number;

  /**
   * The address of the symbol in the process. Omitted if the module is not
   * loaded.
   * @format uint64
   */
  loadAddress?: number;
}
```

## Requests with Additional Properties

### Initialize Request

```typescript
interface InitializeRequestArguments {
  /**
   * Whether the adapter sources `lldbinit` files when initializing the
   * debugger. Before LLDB 21 this was `sourceInitFile`.
   * @since LLDB 21
   */
  $__lldb_sourceInitFile?: boolean;
}
```

```typescript
interface InitializeResponse extends Response {
  body?: Capabilities;
}

interface Capabilities {
  /**
   * The version of lldb same as (`version` command). Before LLDB 21 this was
   * `__lldb.version`.
   * @since LLDB 21
   */
  $__lldb_version?: string;

  /**
   * The debug adapter supports the `__lldb_moduleSymbols` request.
   * @since LLDB 22
   */
  supportsModuleSymbolsRequest?: boolean;
}
```

### ExceptionInfo Request

```typescript
interface ExceptionInfoResponse extends Response {
  body: {
    /**
     * The raw JSON from `SBThread::GetStopReasonExtendedInfoAsJSON`.
     * @since LLDB 24
     */
    $__lldb_stopReasonExtendedInfo?: any;

    /**
     * The raw JSON from `SBProcess::GetExtendedCrashInformation`.
     * @since LLDB 24
     */
    $__lldb_extendedCrashInformation?: any;
  };
}
```

## Events with Additional Properties

### Stopped Event

```typescript
interface StoppedEvent extends Event {
  body: {
    /**
     * The id of the stack frame to focus. It may not be the top frame,
     * for reasons such as:
     * - The frame that called `assert`, after an assertion fails.
     * - The frame of the program rather than of the runtime, after a sanitizer
     *   report.
     * - The frame a frame recognizer selects, such as one created by a script.
     * @format uint64
     * @since LLDB 24
     */
    $__lldb_focusedStackFrameId?: number;
  };
}
```

## Types with Additional Properties

### FunctionBreakpoint

```typescript
interface FunctionBreakpoint {
  /**
   * The names of the modules to restrict the function lookup to. The lookup is
   * restricted to all of them.
   *
   * A name is a file name or a path. A module that is loaded later and matches
   * a name is picked up. If no module matches any of the names, the breakpoint
   * is left unverified.
   * @since LLDB 24
   */
  $__lldb_modules?: string[];
}
```

If there are no modules, the lookup is not restricted. The modules cannot be
updated: a function breakpoint is identified by its function name and its set of
modules, in any order and ignoring duplicates. A request with a different set of
modules refers to a different breakpoint.

### Module

```typescript
interface Module {
  /**
   * The size of the module's debug information as a human readable string,
   * e.g. '12.3 MB'.
   * @since LLDB 12
   */
  debugInfoSize?: string;
}
```

### StackFrame

```typescript
interface StackFrame {
  /**
   * The compile unit of the frame. Use with `moduleId` in the `compileUnits`
   * request.
   * @format uint32
   * @since LLDB 24
   */
  $__lldb_compileUnitId?: number;

  /**
   * Language specific data about the frame, as returned by
   * `SBFrame::GetLanguageSpecificData`, for example `Objective-C runtime
   * version`. Each language runtime defines its keys and clients must ignore
   * keys they do not know. Omitted if the runtime reports nothing.
   */
  $__lldb_languageSpecificData?: any;

  /**
   * True if the stack frame is optimized.
   * @since LLDB 24
   */
  $__lldb_isOptimized?: boolean;
}
```
