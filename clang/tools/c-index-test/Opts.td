include "llvm/Option/LibraryOptions.td"

def IndexTestCoreOptions : OptionsStruct<"">;

defm : BoolField<"dump-imported-module-files", "false", "Print symbols and input files from imported modules">;
defm : ValueField<"fmodule-format", "StringRef", "\"raw\"", "Container format for clang modules and PCH, 'raw' or 'obj'">, MetaVarName<"<format>">;
defm : BoolField<"help", "false", "Display available options">;
defm : BoolField<"ignore-macros", "false", "Skip indexing macros">;
defm : BoolField<"include-locals", "false", "Print local symbols">;
defm : ValueField<"module-file", "StringRef", "", "Path to module file to print symbols from">, MetaVarName<"<file>">;
defm : BoolField<"print-source-symbols", "false", "Print symbols from source">;
