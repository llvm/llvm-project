include "llvm/Option/LibraryOptions.td"

def OffloadArchOptions : OptionsStruct<"">;

defm : BoolField<"help", "false", "Display available options">;
def : AliasOf<"h", "help">, Flags<[HelpHidden]>;
defm : ValueField<"hip-api-version", "StringRef", "\"auto\"", "Select HIP API version for device properties (default: auto)">, MetaVarName<"<auto|r0600|r0000|unversioned>">;
defm : EnumField<"only", "VendorName", "all", "all,amdgpu,nvptx,intel", ["all", "amdgpu", "nvptx", "intel"], "Restrict to vendor (default: all)">;
defm : BoolField<"verbose", "false", "Enable verbose output">;
defm : BoolField<"version", "false", "Display the version of this program">;
