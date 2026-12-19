include "llvm/Option/LibraryOptions.td"

def OffloadBinaryOptions : OptionsStruct<"">;

defm : BoolField<"archive", "false", "Write extracted files to a static archive">;
defm : BoolField<"compress", "false", "Compress the packaged offload binary">;
defm : OptionalEnumField<"compression-format", "compression::Format", "zstd,zlib",
    ["compression::Format::Zstd", "compression::Format::Zlib"],
    "Format used with --compress">;
defm : OptionalValueField<"compression-level", "int",
    "Compression level used with --compress. Requires --compression-format">,
    MetaVarName<"<int>">;
defm : BoolField<"help", "false", "Display available options">;
def : AliasOf<"h", "help">, Flags<[HelpHidden]>;
def : AliasOf<"help-hidden", "help">, Flags<[HelpHidden]>;
def : AliasOf<"help-list", "help">, Flags<[HelpHidden]>;
def : AliasOf<"help-list-hidden", "help">, Flags<[HelpHidden]>;
defm : RepeatedField<"image", "StringRef",
    "List of key and value arguments. Required keywords are 'file' and 'triple'.">,
    MetaVarName<"<key>=<value>,...">;
defm output : ValueField<"o", "StringRef", "", "Write output to <file>.">,
    MetaVarName<"<file>">;
defm : BoolField<"version", "false", "Display the version of this program">;
