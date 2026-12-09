include "llvm/Option/LibraryOptions.td"

def ImportTestOptions : OptionsStruct<"">;

defm : BoolField<"direct", "false", "Use the parsed declarations without indirection">;
defm : BoolField<"dump-ast", "false", "Dump combined AST">;
defm : BoolField<"dump-ir", "false", "Dump IR from final parse">;
defm : ValueField<"expression", "StringRef", "", "Path to a file containing the expression to parse">, MetaVarName<"<file>">;
defm : BoolField<"help", "false", "Display available options">;
defm : RepeatedField<"import", "StringRef", "Path to a file containing declarations to import">, MetaVarName<"<file>">;
defm : BoolField<"objc-arc", "false", "Emable ObjC ARC">;
defm : BoolField<"use-origins", "false", "Use DeclContext origin information for more accurate lookups">;
defm : ValueField<"x", "StringRef", "\"c++\"", "The language to parse (default: c++)">, MetaVarName<"<language>">;
defm : ListField<"Xcc", "StringRef", "Argument to pass to the CompilerInvocation">, MetaVarName<"<arg>">;
