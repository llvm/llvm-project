include "llvm/Option/LibraryOptions.td"

def CIROffloadMergeOptions : OptionsStruct<"">;

defm : BoolField<"combine", "false", "Combine CIR inputs">;
defm : BoolField<"emit-bytecode", "false", "Write the output as bytecode">;
defm : BoolField<"help", "false", "Display available options">;
defm : ValueField<"o", "StringRef", "\"\"",
                  "Output CIR file. In split mode, the prefix of the per-module output files">,
       MetaVarName<"<filename>">;
defm : BoolField<"split", "false", "Split a combined CIR input. With -combine, split the combined inputs directly">;
