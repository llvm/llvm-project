include "llvm/Option/LibraryOptions.td"

def CIROffloadMergeOptions : OptionsStruct<"">;

defm : BoolField<"combine", "false", "Combine CIR inputs">;
defm : BoolField<"disable-cir-infer-launch-bounds", "false",
                 "Do not infer launch bounds from host launch sites (with -opt)">;
defm : BoolField<"disable-cir-prop-kernel-args", "false",
                 "Do not propagate constant kernel arguments (with -opt)">;
defm : BoolField<"emit-bytecode", "false", "Write the output as bytecode">;
defm : BoolField<"help", "false", "Display available options">;
defm : BoolField<"no-pointer-facts", "false",
                 "Do not derive pointer facts from host launches (with -opt)">;
defm : ValueField<"o", "StringRef", "\"\"",
                  "Output CIR file. In split mode, the prefix of the per-module output files">,
       MetaVarName<"<filename>">;
defm : BoolField<"opt", "false",
                 "Run the offload optimization passes on the combined module">;
defm : BoolField<"split", "false", "Split a combined CIR input. With -combine, split the combined inputs directly">;
