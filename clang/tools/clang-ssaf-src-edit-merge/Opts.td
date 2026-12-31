include "llvm/Option/LibraryOptions.td"

def SrcEditMergeOptions : OptionsStruct<"">;

defm : BoolField<"help", "false", "Display available options">;
defm : ValueField<"o", "StringRef", "", "Output path for the merged YAML.">, MetaVarName<"<path>">;
defm : ValueField<"sarif-conflicts-out", "StringRef", "", "Optional path. When supplied, write a SARIF document listing conflict clusters dropped from the merged output.">, MetaVarName<"<path>">;
