include "llvm/Option/LibraryOptions.td"

def ClangReplOptions : OptionsStruct<"">;

// If both -cuda and -hip are given, the later one wins.
defm device : FlagOrEnumField<"cuda", "std::optional<clang::OffloadType>", "", "cuda,hip", ["clang::OffloadType::CUDA", "clang::OffloadType::HIP"], "clang::OffloadType::CUDA", "Enable CUDA">, Flags<[HelpHidden]>;
def : AliasOf<"hip", "cuda=hip">, HelpText<"Enable HIP">, Flags<[HelpHidden]>;
defm : ValueField<"cuda-path", "StringRef", "", "CUDA installation path">, MetaVarName<"<path>">, Flags<[HelpHidden]>;
defm : BoolField<"help", "false", "Display available options">;
defm : BoolField<"help-hidden", "false", "Display all available options">, Flags<[HelpHidden]>;
defm : ValueField<"history-file", "StringRef", "", "Path to the file where command history is stored (default: ~/.clang-repl-history)">, MetaVarName<"<path>">;
defm : BoolField<"host-jit-triple", "false", "Print the host JIT triple">, Flags<[HelpHidden]>;
defm : BoolField<"host-supports-jit", "false", "Print whether the host supports JIT">, Flags<[HelpHidden]>;
defm : RepeatedField<"mllvm", "StringRef", "Additional arguments to forward to LLVM's option processing">, MetaVarName<"<arg>">;
defm : ValueField<"offload-arch", "StringRef", "", "Device offload architecture">, MetaVarName<"<arch>">, Flags<[HelpHidden]>;
def oop_executor : FlagOrEq<["-", "--"], "oop-executor">, Field<"oop_executor", "std::optional<StringRef>", "">, BareValue<"StringRef()">, HelpText<"Launch an out-of-process executor to run code">;
defm : ValueField<"oop-executor-connect", "StringRef", "", "Connect to an out-of-process executor through a TCP socket">, MetaVarName<"<hostname>:<port>">;
def orc_runtime : FlagOrEq<["-", "--"], "orc-runtime">, Field<"orc_runtime", "StringRef", "">, BareValue<"StringRef()">, HelpText<"Path to the ORC runtime">;
defm : ValueField<"rocm-path", "StringRef", "", "ROCm installation path">, MetaVarName<"<path>">, Flags<[HelpHidden]>;
defm : ValueField<"slab-allocate", "StringRef", "", "Allocate from a slab of the given size (allowable suffixes: Kb, Mb, Gb. default = Kb)">, MetaVarName<"<size>">;
defm : BoolField<"use-shared-memory", "false", "Use shared memory to transfer generated code and data">;
defm : ListField<"Xcc", "StringRef", "Argument to pass to the CompilerInvocation">, MetaVarName<"<arg>">;
