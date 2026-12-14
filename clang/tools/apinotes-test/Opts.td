include "llvm/Option/LibraryOptions.td"

def APINotesTestOptions : OptionsStruct<"">;

defm : BoolField<"help", "false", "Display available options">;
defm : ValueField<"o", "StringRef", "\"-\"", "Output filename">, MetaVarName<"<filename>">;
