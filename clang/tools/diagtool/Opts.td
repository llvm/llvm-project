include "llvm/Option/LibraryOptions.td"

def FindDiagnosticIDOptions : OptionsStruct<"">;

defm : BoolField<"help", "false", "Display available options">;
