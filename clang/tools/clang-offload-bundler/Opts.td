include "llvm/Option/LibraryOptions.td"

def ClangOffloadBundlerOptions : OptionsStruct<"">;

defm print_external_commands : BoolField<"###", "false", "Print any external commands that are to be executed instead of actually executing them - for testing purposes.">;
defm : BoolField<"allow-missing-bundles", "false", "Create empty files if bundles are missing when unbundling.">;
defm : ValueField<"bundle-align", "unsigned", "1", "Alignment of bundle for binary files">, MetaVarName<"<uint>">;
defm : BoolField<"check-input-archive", "false", "Check if input heterogeneous archive is valid in terms of TargetID rules.">;
defm : BoolField<"compress", "false", "Compress output file when bundling.">;
defm : OptionalValueField<"compression-level", "int", "Specify the compression level (integer)">, MetaVarName<"<n>">;
defm : BoolField<"help", "false", "Display available options">;
def : AliasOf<"h", "help">, Flags<[HelpHidden]>;
defm : BoolField<"hip-openmp-compatible", "false", "Treat hip and hipv4 offload kinds as compatible with openmp kind, and vice versa.">;
defm : RepeatedField<"input", "StringRef", "Input file. Can be specified multiple times for multiple input files.">, MetaVarName<"<string>">;
defm : ListField<"inputs", "StringRef", "[<input file>,...] (deprecated)">, MetaVarName<"<string>">;
defm list_bundle_ids : BoolField<"list", "false", "List bundle IDs in the bundled file.">;
defm : RepeatedField<"mllvm", "StringRef", "Additional arguments to forward to LLVM's option processing">, MetaVarName<"<arg>">;
defm : RepeatedField<"output", "StringRef", "Output file. Can be specified multiple times for multiple output files.">, MetaVarName<"<string>">;
defm : ListField<"outputs", "StringRef", "[<output file>,...] (deprecated)">, MetaVarName<"<string>">;
defm : ListField<"targets", "StringRef", "[<offload kind>-<target triple>,...]">, MetaVarName<"<string>">;
defm : ValueField<"type", "StringRef", "", "Type of the files to be bundled/unbundled.\n"
                                           "Current supported types are:\n"
                                           "  i    - cpp-output\n"
                                           "  ii   - c++-cpp-output\n"
                                           "  cui  - cuda-cpp-output\n"
                                           "  hipi - hip-cpp-output\n"
                                           "  d    - dependency\n"
                                           "  ll   - llvm\n"
                                           "  bc   - llvm-bc\n"
                                           "  s    - assembler\n"
                                           "  o    - object\n"
                                           "  a    - archive of objects\n"
                                           "  gch  - precompiled-header\n"
                                           "  ast  - clang AST file">, MetaVarName<"<string>">;
defm : BoolField<"unbundle", "false", "Unbundle bundled file into several output files.">;
defm : BoolField<"verbose", "false", "Print debug information.">;
defm : BoolField<"version", "false", "Display the version of this program">;
