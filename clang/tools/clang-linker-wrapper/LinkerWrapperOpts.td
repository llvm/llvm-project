include "llvm/Option/OptParser.td"

def WrapperOnlyOption : OptionFlag;
def DeviceOnlyOption : OptionFlag;
// Each linker flavor is an option visibility, picked with '--linker-flavor='.
// Options tagged with a flavor are parsed only for that flavor; untagged
// options are shared. For example, MSVC-style linkers have no -l or -L, so
// those are GNU-only; otherwise -link and -LTCG would be read as '-l ink' and
// '-L TCG'. A new flavor needs a def here, tags on its options, and a row in
// getFlavorVisibility().
def GNUFlavor : OptionVisibility;
def MSVCFlavor : OptionVisibility;

def help : Flag<["--"], "help">,
  HelpText<"Display available options (--help-hidden for more)">;

def help_hidden : Flag<["--"], "help-hidden">,
  HelpText<"Display all available options">;

// Flags for the linker wrapper.
def linker_path_EQ : Joined<["--"], "linker-path=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<path>">,
  HelpText<"The linker executable to invoke">;
def cuda_path_EQ : Joined<["--"], "cuda-path=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<dir>">,
  HelpText<"Set the system CUDA path">;
def linker_flavor_EQ : Joined<["--"], "linker-flavor=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<gnu|msvc>">,
  HelpText<"Argument style of the host linker (default: gnu)">;
def host_triple_EQ : Joined<["--"], "host-triple=">,
                     Flags<[WrapperOnlyOption]>,
                     MetaVarName<"<triple>">,
                     HelpText<"Triple to use for the host compilation">;
def device_linker_args_EQ : Joined<["--"], "device-linker=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<value> or <triple>=<value>">,
  HelpText<"Arguments to pass to the device linker invocation">;
def device_compiler_args_EQ : Joined<["--"], "device-compiler=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<value> or <triple>=<value>">,
  HelpText<"Arguments to pass to the device compiler invocation">;
def dry_run : Flag<["--"], "dry-run">,
  Flags<[WrapperOnlyOption]>,
  HelpText<"Print program arguments without running">;
def verbose : Flag<["--"], "wrapper-verbose">,
  Flags<[WrapperOnlyOption]>, HelpText<"Verbose output from tools">;
def embed_bitcode : Flag<["--"], "embed-bitcode">,
                    Flags<[WrapperOnlyOption]>,
                    HelpText<"Embed linked bitcode in the module">;
def print_wrapped_module : Flag<["--"], "print-wrapped-module">,
  Flags<[WrapperOnlyOption]>,
  HelpText<"Print the wrapped module's IR for testing">;
def save_temps : Flag<["--"], "save-temps">,
  Flags<[WrapperOnlyOption]>, HelpText<"Save intermediate results">;
def compress : Flag<["--"], "compress">,
  Flags<[WrapperOnlyOption]>, HelpText<"Compress bundled files">;
def compression_level_eq : Joined<["--"], "compression-level=">,
  Flags<[WrapperOnlyOption]>, HelpText<"Specify the compression level (integer)">;

def wrapper_time_trace_eq : Joined<["--"], "wrapper-time-trace=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<file>">,
  HelpText<"Enable time-trace and write the output to <file>">;
def wrapper_time_trace_granularity : Joined<["--"], "wrapper-time-trace-granularity=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<number>">,
  HelpText<"Set the granularity of time-trace updates">;

def wrapper_jobs : Joined<["--"], "wrapper-jobs=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<number>">,
  HelpText<"Sets the number of parallel jobs for device linking. Can be a "
            "positive integer or 'jobserver'.">;

def override_image : Joined<["--"], "override-image=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<kind=file>">,
  HelpText<"Uses the provided file as if it were the output of the device link step">;

def should_extract : CommaJoined<["--"], "should-extract=">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<kind=file>">,
  HelpText<"Set of device architectures we should always extract if found.">;

def emit_fatbin_only
    : Flag<["--"], "emit-fatbin-only">,
      Flags<[WrapperOnlyOption]>,
      HelpText<"Emit fat binary directly without wrapping or host linking">;

def no_canonical_prefixes : Flag<["--"], "no-canonical-prefixes">,
  Flags<[WrapperOnlyOption]>,
  HelpText<"Do not resolve symbolic links, turn relative paths into absolute ones, or do anything else to identify the executable">;

// Flags passed to the device linker.
def arch_EQ : Joined<["--"], "arch=">,
  Flags<[DeviceOnlyOption, HelpHidden]>, MetaVarName<"<arch>">,
  HelpText<"The device subarchitecture">;
def triple_EQ : Joined<["--"], "triple=">,
  Flags<[DeviceOnlyOption, HelpHidden]>, MetaVarName<"<triple>">,
  HelpText<"The device target triple">;
def code_EQ : Joined<["--"], "code=">,
  Flags<[DeviceOnlyOption, HelpHidden]>, MetaVarName<"<device>">,
  HelpText<"A real device to compile an image ahead of time for">;
def no_embed_virtual_arch : Flag<["--"], "no-embed-virtual-arch">,
  Flags<[DeviceOnlyOption, HelpHidden]>,
  HelpText<"Drop the virtual architecture code from device code compiled "
           "ahead of time">;
def whole_program : Flag<["--"], "whole-program">,
  Flags<[DeviceOnlyOption, HelpHidden]>,
  HelpText<"LTO has visibility of all input files">;
def linker_arg_EQ : Joined<["--"], "linker-arg=">,
  Flags<[DeviceOnlyOption, HelpHidden]>,
  HelpText<"An extra argument to be passed to the linker">;
def compiler_arg_EQ : Joined<["--"], "compiler-arg=">,
  Flags<[DeviceOnlyOption, HelpHidden]>,
  HelpText<"An extra argument to be passed to the compiler">;

// Arguments for the LLVM backend.
def mllvm : Separate<["-"], "mllvm">, Flags<[WrapperOnlyOption]>,
  MetaVarName<"<arg>">,
  HelpText<"Arguments passed to LLVM, including Clang invocations, for which "
           "the '-mllvm' prefix is preserved. Use '-mllvm --help' for a list "
           "of options.">;
def offload_opt_eq_minus : Joined<["--", "-"], "offload-opt=">, Flags<[HelpHidden, WrapperOnlyOption]>,
  HelpText<"Options passed to LLVM, not including the Clang invocation. Use "
           "'--offload-opt=--help' for a list of options.">;

// Options accepted in -mllvm and --offload-opt= values, which are forwarded to
// the linkers, and not on the wrapper's own command line.
def LLVMOption : OptionVisibility;
def grp_llvm : OptionGroup<"llvm">, HelpText<"OPTIONS (after -mllvm or --offload-opt=)">;

multiclass LLVMEq<string name, string help> {
  def NAME : Joined<["--", "-"], name # "=">, HelpText<help>;
  def : Separate<["--", "-"], name>, Alias<!cast<Joined>(NAME)>;
}

let Group = grp_llvm, Visibility = [LLVMOption] in {
defm pass_remarks_filter : LLVMEq<"pass-remarks-filter", "Only record optimization remarks from passes whose names match the given regular expression">, MetaVarName<"<regex>">;
defm pass_remarks_format : LLVMEq<"pass-remarks-format", "The format used for serializing remarks (default: YAML)">, MetaVarName<"<format>">;
defm pass_remarks_hotness_threshold : LLVMEq<"pass-remarks-hotness-threshold", "Minimum profile count required for an optimization remark to be output. Use 'auto' to apply the threshold from profile summary.">, MetaVarName<"<N or 'auto'>">, Flags<[HelpHidden]>;
defm pass_remarks_output : LLVMEq<"pass-remarks-output", "Output filename for pass remarks">, MetaVarName<"<filename>">;
def pass_remarks_with_hotness : Flag<["--", "-"], "pass-remarks-with-hotness">, Flags<[HelpHidden]>, HelpText<"With PGO, include profile count in optimization remarks">;
defm passes : LLVMEq<"passes", "A textual description of the pass pipeline. To have analysis passes available before a certain pass, add 'require<foo-analysis>'. '-passes' overrides the pass pipeline (but not all effects) from specifying '--opt-level=O?' (O2 is the default) to clang-linker-wrapper.  Be sure to include the corresponding 'default<O?>' in '-passes'.">, MetaVarName<"<pipeline>">;
def : Joined<["-", "--"], "p=">, Alias<passes>, Flags<[HelpHidden]>, MetaVarName<"<pipeline>">, HelpText<"Alias for -passes">;
def : Separate<["-", "--"], "p">, Alias<passes>, Flags<[HelpHidden]>, MetaVarName<"<pipeline>">, HelpText<"Alias for -passes">;
}

// Standard linker flags also used by the linker wrapper.
def sysroot_EQ : Joined<["--"], "sysroot=">, HelpText<"Set the system root">;

// GNU-only: MSVC-style linkers use '-out:', and a '-o' prefix would eat options
// such as '-opt:ref' and '-order:@file'.
def o : JoinedOrSeparate<["-"], "o">, MetaVarName<"<path>">,
  Visibility<[GNUFlavor]>, HelpText<"Path to file to write output">;
def output_EQ : Joined<["--"], "output=">, Alias<o>, Flags<[HelpHidden]>,
  Visibility<[GNUFlavor]>, HelpText<"Alias for -o">;
def output : Separate<["--"], "output">, Alias<o>, Flags<[HelpHidden]>,
  Visibility<[GNUFlavor]>, HelpText<"Alias for -o">;

// GNU-style library and library path options. The driver renders them as
// 'foo.lib' and '-libpath:' for MSVC-style linkers.
def library_path : JoinedOrSeparate<["-"], "L">, MetaVarName<"<dir>">,
  Visibility<[GNUFlavor]>,
  HelpText<"Add <dir> to the library search path">;
def library_path_S : Separate<["--", "-"], "library-path">,
  Flags<[HelpHidden]>, Visibility<[GNUFlavor]>, Alias<library_path>;
def library_path_EQ : Joined<["--", "-"], "library-path=">,
  Flags<[HelpHidden]>, Visibility<[GNUFlavor]>, Alias<library_path>;

def library : JoinedOrSeparate<["-"], "l">, MetaVarName<"<libname>">,
  Visibility<[GNUFlavor]>,
  HelpText<"Search for library <libname>">;
def library_S : Separate<["--", "-"], "library">,
  Flags<[HelpHidden]>, Visibility<[GNUFlavor]>, Alias<library>;
def library_EQ : Joined<["--", "-"], "library=">,
  Flags<[HelpHidden]>, Visibility<[GNUFlavor]>, Alias<library>;

def rpath : Separate<["--", "-"], "rpath">;
def rpath_EQ : Joined<["--", "-"], "rpath=">, Flags<[HelpHidden]>, Alias<rpath>;

def version : Flag<["--", "-"], "version">, Flags<[HelpHidden]>;

def whole_archive : Flag<["--", "-"], "whole-archive">, Flags<[HelpHidden]>;
def no_whole_archive : Flag<["--", "-"], "no-whole-archive">, Flags<[HelpHidden]>;

def relocatable : Flag<["--", "-"], "relocatable">, 
    HelpText<"Link device code to create a relocatable offloading application">;
def r : Flag<["-"], "r">, Alias<relocatable>;

// ld64-style linker options.
def syslibroot : Separate<["-"], "syslibroot">, Flags<[HelpHidden]>;

// ld64-style linker options, defined so they are not parsed as -l or -o.
def lto_library : Separate<["-"], "lto_library">, Flags<[HelpHidden]>;
def object_path_lto : Separate<["-"], "object_path_lto">, Flags<[HelpHidden]>;

// link.exe-style linker options.
def out : Joined<["/", "-", "/?", "-?"], "out:">, Flags<[HelpHidden]>;
def libpath : Joined<["/", "-", "/?", "-?"], "libpath:">, Flags<[HelpHidden]>,
  Visibility<[MSVCFlavor]>;
def wholearchive_file : Joined<["/", "-", "/?", "-?"], "wholearchive:">,
  Flags<[HelpHidden]>, Visibility<[MSVCFlavor]>;
def wholearchive_flag : Flag<["/", "-", "/?", "-?"], "wholearchive">,
  Flags<[HelpHidden]>, Visibility<[MSVCFlavor]>;
