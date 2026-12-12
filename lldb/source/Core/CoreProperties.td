include "../../include/lldb/Core/PropertiesBase.td"

let Definition = "modulelist", Path = "symbols" in {
  def EnableExternalLookup: Property<"enable-external-lookup", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Control the use of external tools and repositories to locate symbol files. Directories listed in target.debug-file-search-paths and directory of the executable are always checked first for separate debug info files. Then depending on this setting: On macOS, Spotlight would be also used to locate a matching .dSYM bundle based on the UUID of the executable. On NetBSD, directory /usr/libdata/debug would be also searched. On platforms other than NetBSD directory /usr/lib/debug would be also searched. If all other methods fail there may be symbol-locator plugins that, if configured properly, will also attempt to acquire symbols. The debuginfod plugin defaults to the DEGUFINFOD_URLS environment variable which is configurable through the 'plugin.symbol-locator.debuginfod.server_urls' setting.">;
  def EnableBackgroundLookup: Property<"enable-background-lookup", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Alias for backward compatibility: when enabled this is the equivalent to 'symbols.auto-download background'.">;
  def AutoDownload: Property<"auto-download", "Enum">,
    Global,
    DefaultEnumValue<"eSymbolDownloadOff">,
    EnumValues<"OptionEnumValues(g_auto_download_enum_values)">,
    Desc<"On macOS, automatically download symbols with dsymForUUID (or an equivalent script/binary) for relevant images in the debug session.">;
  def SharedCacheBinaryLoading: Property<"shared-cache-binary-loading", "Enum">,
    Global,
    DefaultEnumValue<"eSymbolSharedCacheUseHostAndInferiorSharedCache">,
    EnumValues<"OptionEnumValues(g_shared_cache_use_enum_values)">,
    Desc<"On macOS, lldb can use its own in-memory shared cache, or operate on shared cache binaries directly, this setting controls which are used.">;
  def ClangModulesCachePath: Property<"clang-modules-cache-path", "FileSpec">,
    Global,
    DefaultStringValue<"">,
    Desc<"The path to the clang modules cache directory (-fmodules-cache-path).">;
  def SymLinkPaths: Property<"debug-info-symlink-paths", "FileSpecList">,
    Global,
    DefaultStringValue<"">,
    Desc<"Debug info path which should be resolved while parsing, relative to the host filesystem.">;
  def EnableLLDBIndexCache: Property<"enable-lldb-index-cache", "Boolean">,
    Global,
    DefaultFalse,
    Deprecated<"use 'symbols.lldb-index-cache.type.symtab' and 'symbols.lldb-index-cache.type.dwarf-index' instead">,
    Desc<"Enable caching for debug sessions in LLDB. LLDB can cache data for each module for improved performance in subsequent debug sessions.  Modules read out of memory are cached (enabled by default) via the symbols.enable-lldb-index-cache-memory-modules setting.">;
  def EnableLLDBIndexCacheMemoryModules: Property<"enable-lldb-index-cache-memory-modules", "Boolean">,
    Global,
    DefaultTrue,
    Deprecated<"use 'symbols.lldb-index-cache.type.memory-module-symtab' instead">,
    Desc<"Enable symbol table caching for memory-read binaries. LLDB can cache the symbol table memory-read binaries, for improved performance in subsequent debug sessions.">;
  def LLDBIndexCachePath: Property<"lldb-index-cache-path", "FileSpec">,
    Global,
    DefaultStringValue<"">,
    Deprecated<"use 'symbols.lldb-index-cache.path' instead">,
    Desc<"The path to the LLDB index cache directory.">;
  def LLDBIndexCacheMaxByteSize: Property<"lldb-index-cache-max-byte-size", "UInt64">,
    Global,
    DefaultUnsignedValue<0>,
    Deprecated<"use 'symbols.lldb-index-cache.max-byte-size' instead">,
    Desc<"The maximum size for the LLDB index cache directory in bytes. A value over the amount of available space on the disk will be reduced to the amount of available space. A value of 0 disables the absolute size-based pruning.">;
  def LLDBIndexCacheMaxPercent: Property<"lldb-index-cache-max-percent", "UInt64">,
    Global,
    DefaultUnsignedValue<0>,
    Deprecated<"use 'symbols.lldb-index-cache.max-percent' instead">,
    Desc<"The maximum size for the cache directory in terms of percentage of the available space on the disk. Set to 100 to indicate no limit, 50 to indicate that the cache size will not be left over half the available disk space. A value over 100 will be reduced to 100. A value of 0 disables the percentage size-based pruning.">;
  def LLDBIndexCacheExpirationDays: Property<"lldb-index-cache-expiration-days", "UInt64">,
    Global,
    DefaultUnsignedValue<7>,
    Deprecated<"use 'symbols.lldb-index-cache.expiration-days' instead">,
    Desc<"The expiration time in days for a file. When a file hasn't been accessed for the specified amount of days, it is removed from the cache. A value of 0 disables the expiration-based pruning.">;
  def LoadSymbolOnDemand: Property<"load-on-demand", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Enable on demand symbol loading in LLDB. LLDB will load debug info on demand for each module based on various conditions (e.g. matched breakpoint, resolved stack frame addresses and matched global variables/function symbols in symbol table) to improve performance. Please refer to docs/use/ondemand.rst for details.">;
  def DemangledNameInfoCacheSize: Property<"demangled-name-info-cache-size", "UInt64">,
    Global,
    DefaultUnsignedValue<4096>,
    Desc<"The maximum number of formatted function names to cache. A value of 0 disables the cache.">;
}

let Definition = "modulelist_index_cache", Path = "symbols.lldb-index-cache" in {
  def IndexCacheForceDisable: Property<"force-disable", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Disable all caching of module data on disk, whatever the symbols.lldb-index-cache.type settings are. When this is set, LLDB will not create, read from, or write to the cache directory.">;
  def IndexCachePath: Property<"path", "FileSpec">,
    Global,
    DefaultStringValue<"">,
    Desc<"The path to the LLDB index cache directory. The default is a directory in the platform's cache directory, or the LLDB_DEFAULT_INDEX_CACHE_DIR environment variable if it is set and not empty.">;
  def IndexCacheMaxByteSize: Property<"max-byte-size", "UInt64">,
    Global,
    DefaultUnsignedValue<0>,
    Desc<"The maximum size for the LLDB index cache directory in bytes. A value over the amount of available space on the disk will be reduced to the amount of available space. A value of 0 disables the absolute size-based pruning.">;
  def IndexCacheMaxPercent: Property<"max-percent", "UInt64">,
    Global,
    DefaultUnsignedValue<0>,
    Desc<"The maximum size for the cache directory in terms of percentage of the available space on the disk. Set to 100 to indicate no limit, 50 to indicate that the cache size will not be left over half the available disk space. A value over 100 will be reduced to 100. A value of 0 disables the percentage size-based pruning.">;
  def IndexCacheExpirationDays: Property<"expiration-days", "UInt64">,
    Global,
    DefaultUnsignedValue<7>,
    Desc<"The expiration time in days for a file. When a file hasn't been accessed for the specified amount of days, it is removed from the cache. A value of 0 disables the expiration-based pruning.">;
}

let Definition = "modulelist_index_cache_type", Path = "symbols.lldb-index-cache.type" in {
  def IndexCacheTypeSymtab: Property<"symtab", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Cache the symbol tables of modules read from files, for improved performance in subsequent debug sessions.">;
  def IndexCacheTypeDwarfIndex: Property<"dwarf-index", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Cache the indexes that LLDB builds for DWARF debug info that has no accelerator tables, for improved performance in subsequent debug sessions.">;
  def IndexCacheTypeMemoryModuleSymtab: Property<"memory-module-symtab", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Cache the symbol tables of modules read out of process memory, for improved performance in subsequent debug sessions.">;
  def IndexCacheTypeMemoryModuleHeaderBytes: Property<"memory-module-header-bytes", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Cache the header bytes (e.g. the Mach-O header and load commands) of modules read out of process memory, for improved performance in subsequent debug sessions.">;
  def IndexCacheTypeBloomFilter: Property<"bloom-filter", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Cache Bloom filters of the symbol names in each module's symbol table, in the LLDB index cache directory. Relocatable object files and modules read out of process memory don't get them. When a module's cached Bloom filters are available, LLDB defers loading its full symbol table until something needs it.">;
}

let Definition = "modulelist_experimental", Path = "symbols.experimental" in {
  def EnableTypeSystemClike: Property<"enable-typesystem-clike", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Use TypeSystemClike to model C/C++/Objective-C types in LLDB.">;
  def TypeSystemClangThreadSafety: Property<"typesystem-clang-thread-safety", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Guard all accesses to Clang-based type systems with a lock, "
         "which allows them to be used from several threads at the same time "
         "(e.g., when evaluating expressions in several targets that share the same modules). "
         "When this setting is enabled, the Objective-C runtime is not loaded "
         "for live processes, so Objective-C types and expressions don't work.">;
}

let Definition = "diagnostics", Path = "diagnostics" in {
  def CollectBinaries: Property<"collect-binaries", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"When enabled, a diagnostics bundle also collects the main executable, its symbol file, and the core file (when debugging one) to help reproduce the bug. These files can be large and may contain sensitive data (a core file captures process memory), so this is off by default.">;
  def SuggestBugReport: Property<"suggest-bugreport", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Follow errors that may be bugs in LLDB with a note suggesting the 'bugreport' command.">;
}

#ifndef NDEBUG
let Definition = "testing", Path = "testing" in {
  def InjectVarLocListError
      : Property<"inject-variable-location-error", "Boolean">,
        Global,
        DefaultFalse,
        Desc<"Used for testing LLDB only. Hide locations of local variables.">;
  def SafeAutoloadPaths : Property<"safe-auto-load-paths", "FileSpecList">,
                          DefaultStringValue<"">,
                          Desc<"List of paths that LLDB will automatically "
                               "load scripting resources from.">;
  def DeprecatedSetting : Property<"deprecated-setting", "Boolean">,
                          Global,
                          DefaultFalse,
                          Deprecated<"there is no replacement for this "
                                     "setting">,
                          Desc<"Used for testing LLDB only. This setting has "
                               "no effect.">;
}
#endif

let Definition = "debugger", Path = "" in {
  def AutoConfirm: Property<"auto-confirm", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"If true all confirmation prompts will receive their default reply.">;
  def DisassemblyFormat: Property<"disassembly-format", "FormatEntity">,
    Global,
    DefaultStringValue<"{${function.initial-function}{${module.file.basename}`}{${function.name-without-args}}:\\\\n}{${function.changed}\\\\n{${module.file.basename}`}{${function.name-without-args}}:\\\\n}{${ansi.fg.yellow}${current-pc-arrow}${ansi.normal} }${addr-file-or-load}{ <${function.concrete-only-addr-offset-no-padding}>}: ">,
    Desc<"The default disassembly format string to use when disassembling instruction sequences.">;
  def FrameFormat: Property<"frame-format", "FormatEntity">,
    Global,
    DefaultStringValue<"frame #${frame.index}: {${ansi.fg.cyan}${frame.pc}${ansi.normal} }{${module.file.basename}{`}}{${function.name-with-args}{${frame.no-debug}${function.pc-offset}}}{ at ${ansi.fg.cyan}${line.file.basename}${ansi.normal}:${ansi.fg.yellow}${line.number}${ansi.normal}{:${ansi.fg.yellow}${line.column}${ansi.normal}}}${frame.kind}{${function.is-optimized} [opt]}{${function.is-inlined} [inlined]}{${frame.is-artificial} [artificial]}\\\\n">,
    Desc<"The default frame format string to use when displaying stack frame information for threads.">;
  def NotiftVoid: Property<"notify-void", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Notify the user explicitly if an expression returns void (default: false).">;
  def Prompt: Property<"prompt", "String">,
    Global,
    DefaultEnumValue<"OptionValueString::eOptionEncodeCharacterEscapeSequences">,
    DefaultStringValue<"(lldb) ">,
    Desc<"The debugger command line prompt displayed for the user.">;
  def PromptAnsiPrefix: Property<"prompt-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.faint}">,
    Desc<"When in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the prompt.">;
  def PromptAnsiSuffix: Property<"prompt-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the prompt.">;
  def ScriptLanguage: Property<"script-lang", "Enum">,
    Global,
    DefaultEnumValue<"eScriptLanguagePython">,
    EnumValues<"OptionEnumValues(g_language_enumerators)">,
    Desc<"The script language to be used for evaluating user-written scripts.">;
  def REPLLanguage: Property<"repl-lang", "Language">,
    Global,
    DefaultEnumValue<"eLanguageTypeUnknown">,
    Desc<"The language to use for the REPL.">;
  def StopDisassemblyCount: Property<"stop-disassembly-count", "UInt64">,
    Global,
    DefaultUnsignedValue<4>,
    Desc<"The number of disassembly lines to show when displaying a stopped context.">;
  def StopDisassemblyDisplay
      : Property<"stop-disassembly-display", "Enum">,
        Global,
        DefaultEnumValue<"eStopDisassemblyTypeNoDebugInfo">,
        EnumValues<"OptionEnumValues(g_show_disassembly_enum_values)">,
        Desc<"Control when to display disassembly when displaying a stopped "
             "context.">;
  def StopDisassemblyMaxSize: Property<"stop-disassembly-max-size", "UInt64">,
    Global,
    DefaultUnsignedValue<32000>,
    Desc<"The size limit to use when disassembling large functions (default: 32KB).">;
  def StopLineCountAfter: Property<"stop-line-count-after", "UInt64">,
    Global,
    DefaultUnsignedValue<3>,
    Desc<"The number of sources lines to display that come after the current source line when displaying a stopped context.">;
  def StopLineCountBefore: Property<"stop-line-count-before", "UInt64">,
    Global,
    DefaultUnsignedValue<3>,
    Desc<"The number of sources lines to display that come before the current source line when displaying a stopped context.">;
  def HighlightSource: Property<"highlight-source", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, LLDB will highlight the displayed source code.">;
  def MarkHiddenFrames: Property<"mark-hidden-frames", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, LLDB will add a marker to delimit hidden frames in backtraces.">;
  def StopShowColumn: Property<"stop-show-column", "Enum">,
    DefaultEnumValue<"eStopShowColumnAnsiOrCaret">,
    EnumValues<"OptionEnumValues(s_stop_show_column_values)">,
    Desc<"If true, LLDB will use the column information from the debug info to mark the current position when displaying a stopped context.">;
  def StopShowColumnAnsiPrefix: Property<"stop-show-column-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.underline}">,
    Desc<"When displaying the column marker in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the column to be marked.">;
  def StopShowColumnAnsiSuffix: Property<"stop-show-column-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying the column marker in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the column to be marked.">;
  def StopShowLineMarkerAnsiPrefix: Property<"stop-show-line-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.fg.yellow}">,
    Desc<"When displaying the line marker in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the line to be marked.">;
  def StopShowLineMarkerAnsiSuffix: Property<"stop-show-line-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying the line marker in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the line to be marked.">;
  def TerminalWidth: Property<"term-width", "UInt64">,
    Global,
    DefaultUnsignedValue<80>,
    Desc<"The maximum number of columns to use for displaying text.">;
  def TerminalHeight: Property<"term-height", "UInt64">,
    Global,
    DefaultUnsignedValue<24>,
    Desc<"The number of rows used for displaying text.">;
  def ThreadFormat: Property<"thread-format", "FormatEntity">,
    Global,
    DefaultStringValue<"thread #${thread.index}: tid = ${thread.id%tid}{, ${frame.pc}}{ ${module.file.basename}{`${function.name-with-args}{${frame.no-debug}${function.pc-offset}}}}{ at ${ansi.fg.cyan}${line.file.basename}${ansi.normal}:${ansi.fg.yellow}${line.number}${ansi.normal}{:${ansi.fg.yellow}${line.column}${ansi.normal}}}{, name = ${ansi.fg.green}'${thread.name}'${ansi.normal}}{, queue = ${ansi.fg.green}'${thread.queue}'${ansi.normal}}{, activity = ${ansi.fg.green}'${thread.info.activity.name}'${ansi.normal}}{, ${thread.info.trace_messages} messages}{, stop reason = ${ansi.fg.red}${thread.stop-reason}${ansi.normal}}{\\\\nReturn value: ${thread.return-value}}{\\\\nCompleted expression: ${thread.completed-expression}}\\\\n">,
    Desc<"The default thread format string to use when displaying thread information.">;
  def ThreadStopFormat: Property<"thread-stop-format", "FormatEntity">,
    Global,
    DefaultStringValue<"thread #${thread.index}{, name = '${thread.name}'}{, queue = ${ansi.fg.green}'${thread.queue}'${ansi.normal}}{, activity = ${ansi.fg.green}'${thread.info.activity.name}'${ansi.normal}}{, ${thread.info.trace_messages} messages}{, stop reason = ${ansi.fg.red}${thread.stop-reason}${ansi.normal}}{\\\\nReturn value: ${thread.return-value}}{\\\\nCompleted expression: ${thread.completed-expression}}\\\\n">,
    Desc<"The default thread format  string to use when displaying thread information as part of the stop display.">;
  def UseExternalEditor: Property<"use-external-editor", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Whether to use an external editor or not.">;
  def ExternalEditor: Property<"external-editor", "String">,
    Global,
    DefaultStringValue<"">,
    Desc<"External editor to use when use-external-editor is enabled.">;
  def UseColor: Property<"use-color", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Whether to use Ansi color codes or not.">;
  def ShowProgress
      : Property<"show-progress", "Boolean">,
        Global,
        DefaultTrue,
        Desc<"Whether to show progress using Operating System Command (OSC) "
             "Sequences in supporting terminal emulators.">;
  def ShowProgressAnsiPrefix: Property<"show-progress-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.faint}">,
    Desc<"When displaying progress in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the progress message.">;
  def ShowProgressAnsiSuffix: Property<"show-progress-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying progress in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the progress message.">;
  def LabelAnsiPrefix: Property<"label-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.fg.green}${ansi.bold}">,
    Desc<"When displaying a field label in command output in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the label.">;
  def LabelAnsiSuffix: Property<"label-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying a field label in command output in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the label.">;
  def TitleAnsiPrefix: Property<"title-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.fg.cyan}${ansi.bold}">,
    Desc<"When displaying the title of an entry in a list in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the title.">;
  def TitleAnsiSuffix: Property<"title-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying the title of an entry in a list in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the title.">;
  def DividerAnsiPrefix: Property<"divider-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.faint}">,
    Desc<"When displaying the divider between entries of a list in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the divider.">;
  def DividerAnsiSuffix: Property<"divider-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying the divider between entries of a list in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the divider.">;
  def ShowStatusline: Property<"show-statusline", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Whether to show a statusline at the bottom of the terminal (not supported on Windows).">;
  def Separator : Property<"separator", "String">,
                  Global,
                  DefaultStringValue<"│ ">,
                  Desc<"A separator used, e.g., in the status line.">;
  def StatuslineFormat
      : Property<"statusline-format", "FormatEntity">,
        Global,
        DefaultStringValue<
            "${ansi.negative}{${target.file.basename}|no target}{ "
            "${separator}${line.file.basename}:${line.number}:${line.column}}{ "
            "${separator}${thread.stop-reason}}{ "
            "${separator}{${progress.count} }${progress.message}}">,
        Desc<"The default statusline format string.">;

  def ShowDisabledAnsiPrefix
      : Property<"disable-ansi-prefix", "String">,
        Global,
        DefaultStringValue<"${ansi.faint}">,
        Desc<"If something has been disabled in a color-enabled terminal, use "
             "the ANSI terminal code specified immediately before whatever has "
             "been disabled.">;
  def ShowDisabledAnsiSuffix
      : Property<"disable-ansi-suffix", "String">,
        Global,
        DefaultStringValue<"${ansi.normal}">,
        Desc<"When something has been disabled in a color-enabled terminal, use "
             "the ANSI terminal code specified immediately after whatever has "
             "been disabled.">;

  def UseSourceCache: Property<"use-source-cache", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"Whether to cache source files in memory or not.">;
  def AutoOneLineSummaries: Property<"auto-one-line-summaries", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, LLDB will automatically display small structs in one-liner format (default: true).">;
  def AutoIndent: Property<"auto-indent", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, LLDB will auto indent/outdent code. Currently only supported in the REPL (default: true).">;
  def PrintDecls: Property<"print-decls", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, LLDB will print the values of variables declared in an expression. Currently only supported in the REPL (default: true).">;
  def TabSize: Property<"tab-size", "UInt64">,
    Global,
    DefaultUnsignedValue<2>,
    Desc<"The tab size to use when indenting code in multi-line input mode (default: 2).">;
  def EscapeNonPrintables: Property<"escape-non-printables", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, LLDB will automatically escape non-printable and escape characters when formatting strings.">;
  def FrameFormatUnique: Property<"frame-format-unique", "FormatEntity">,
    Global,
    DefaultStringValue<"frame #${frame.index}: {${ansi.fg.cyan}${frame.pc}${ansi.normal} }{${module.file.basename}{`}}{${function.name-without-args}{${frame.no-debug}${function.pc-offset}}}{ at ${ansi.fg.cyan}${line.file.basename}${ansi.normal}:${ansi.fg.yellow}${line.number}${ansi.normal}{:${ansi.fg.yellow}${line.column}${ansi.normal}}}${frame.kind}{${function.is-optimized} [opt]}{${function.is-inlined} [inlined]}{${frame.is-artificial} [artificial]}\\\\n">,
    Desc<"The default frame format string to use when displaying stack frame information for threads from thread backtrace unique.">;
  def ShowAutosuggestion: Property<"show-autosuggestion", "Enum">,
    Global,
    DefaultEnumValue<"eAutosuggestionOff">,
    EnumValues<"OptionEnumValues(g_show_autosuggestion_enum_values)">,
    Desc<"Controls whether LLDB shows suggestions to complete the command the user typed. Suggestions may be accepted using Ctrl-F. Use 'true' to suggest from previously entered commands, 'tab-mode' to suggest the prefix that would be inserted by tab completion, or 'false' to disable suggestions.">;
  def ShowAutosuggestionAnsiPrefix: Property<"show-autosuggestion-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.faint}">,
    Desc<"When displaying suggestion in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the suggestion.">;
  def ShowAutosuggestionAnsiSuffix: Property<"show-autosuggestion-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying suggestion in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the suggestion.">;
  def ShowRegexMatchAnsiPrefix: Property<"show-regex-match-ansi-prefix", "String">,
    Global,
    DefaultStringValue<"${ansi.fg.red}">,
    Desc<"When displaying a regex match in a color-enabled terminal, use the ANSI terminal code specified in this format immediately before the match.">;
  def ShowRegexMatchAnsiSuffix: Property<"show-regex-match-ansi-suffix", "String">,
    Global,
    DefaultStringValue<"${ansi.normal}">,
    Desc<"When displaying a regex match in a color-enabled terminal, use the ANSI terminal code specified in this format immediately after the match.">;
  def ShowDontUsePoHint: Property<"show-dont-use-po-hint", "Boolean">,
    Global,
    DefaultTrue,
    Desc<"If true, and object description was requested for a type that does not implement it, LLDB will print a hint telling the user to consider using p instead.">;
  def DWIMPrintVerbosity: Property<"dwim-print-verbosity", "Enum">,
    Global,
    DefaultEnumValue<"eDWIMPrintVerbosityNone">,
    EnumValues<"OptionEnumValues(g_dwim_print_verbosities)">,
    Desc<"The verbosity level used by dwim-print.">;
  def ShowInlineDiagnostics: Property<"show-inline-diagnostics", "Boolean">,
    Global,
    DefaultFalse,
    Desc<"Controls whether diagnostics can refer directly to the command input, drawing arrows to it. If false, diagnostics will echo the input.">;
}
