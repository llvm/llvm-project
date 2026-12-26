// We try to create options similar to lld's.  That way, options passed to clang
// -Xoffload-linker can be the same whether offloading to nvptx or amdgpu.

include "llvm/Option/OptParser.td"

def WrapperOnlyOption : OptionFlag;

def help : Flag<["-", "--"], "help">,
  HelpText<"Display available options (--help-hidden for more)">;

def help_hidden : Flag<["-", "--"], "help-hidden">,
  HelpText<"Display all available options">;

def verbose : Flag<["-"], "v">, HelpText<"Print verbose information">;
def version : Flag<["--"], "version">,
  HelpText<"Display the version number and exit">;

def cuda_path_EQ : Joined<["--"], "cuda-path=">, Flags<[WrapperOnlyOption]>,
  MetaVarName<"<dir>">, HelpText<"Set the system CUDA path">;
def ptxas_path_EQ : Joined<["--"], "ptxas-path=">, Flags<[WrapperOnlyOption]>,
  MetaVarName<"<dir>">, HelpText<"Set the 'ptxas' path">;
def Xptxas : Separate<["-", "--"], "Xptxas">, Flags<[WrapperOnlyOption]>,
  MetaVarName<"<arg>">, HelpText<"Pass <arg> to the 'ptxas' invocation">;
def Xptxas_EQ : Joined<["-", "--"], "Xptxas=">, Flags<[HelpHidden]>,
  Alias<Xptxas>;

def o : JoinedOrSeparate<["-"], "o">, MetaVarName<"<path>">,
  HelpText<"Path to file to write output">;
def output : Separate<["--"], "output-file">, Alias<o>, Flags<[HelpHidden]>,
  HelpText<"Alias for -o">;

def library_path : JoinedOrSeparate<["-"], "L">, MetaVarName<"<dir>">,
  HelpText<"Add <dir> to the library search path">;
def library_path_S : Separate<["--", "-"], "library-path">, Flags<[HelpHidden]>,
  Alias<library_path>;
def library_path_EQ : Joined<["--", "-"], "library-path=">, Flags<[HelpHidden]>,
  Alias<library_path>;

def library : JoinedOrSeparate<["-"], "l">, MetaVarName<"<libname>">,
  HelpText<"Search for library <libname>">;
def library_S : Separate<["--", "-"], "library">, Flags<[HelpHidden]>,
  Alias<library_path>;
def library_EQ : Joined<["--", "-"], "library=">, Flags<[HelpHidden]>,
  Alias<library_path>;

def plugin : JoinedOrSeparate<["--", "-"], "plugin">,
  Flags<[HelpHidden, WrapperOnlyOption]>;

def arch : Separate<["--", "-"], "arch">,
  HelpText<"Specify the 'sm_' name of the target architecture">;
def : Joined<["--", "-"], "plugin-opt=mcpu=">,
  Flags<[HelpHidden, WrapperOnlyOption]>, Alias<arch>;

def g : Flag<["-"], "g">, HelpText<"Specify that this was a debug compile">;
def debug : Flag<["--"], "debug">, Alias<g>;

def lto_emit_llvm : Flag<["--"], "lto-emit-llvm">, Flags<[WrapperOnlyOption]>,
  HelpText<"Emit LLVM-IR bitcode">;
def lto_emit_asm : Flag<["--"], "lto-emit-asm">, Flags<[WrapperOnlyOption]>,
  HelpText<"Emit assembly code">;

def u : JoinedOrSeparate<["-"], "u">, Flags<[WrapperOnlyOption]>,
  HelpText<"Force undefined symbol during linking">;
def undefined : JoinedOrSeparate<["--"], "undefined">, Alias<u>;

def O : Joined<["--", "-"], "plugin-opt=O">,
  Flags<[WrapperOnlyOption]>, MetaVarName<"<O0, O1, O2, or O3>">,
  HelpText<"Optimization level for LTO">;

def thinlto : Joined<["--", "-"], "plugin-opt=thinlto">,
  Flags<[WrapperOnlyOption]>, HelpText<"Enable the thin-lto backend">;
def lto_partitions : Joined<["--", "-"], "plugin-opt=lto-partitions=">,
  Flags<[WrapperOnlyOption]>, HelpText<"Number of LTO codegen partitions">;
def jobs : Joined<["--", "-"], "plugin-opt=jobs=">,
  Flags<[WrapperOnlyOption]>, HelpText<"Number of LTO codegen partitions">;
def : Joined<["--", "-"], "plugin-opt=emit-llvm">,
  Flags<[WrapperOnlyOption]>, Alias<lto_emit_llvm>;
def : Joined<["--", "-"], "plugin-opt=emit-asm">,
  Flags<[WrapperOnlyOption]>, Alias<lto_emit_asm>;

def opt_remarks_filename : Joined<["--", "-"], "plugin-opt=opt-remarks-filename=">,
  Flags<[WrapperOnlyOption]>, HelpText<"YAML output file for optimization remarks">;
def opt_remarks_format : Joined<["--", "-"], "plugin-opt=opt-remarks-format=">,
  Flags<[WrapperOnlyOption]>, HelpText<"The format used for serializing remarks (default: YAML)">;
def opt_remarks_passes : Joined<["--", "-"], "plugin-opt=opt-remarks-passes=">,
  Flags<[WrapperOnlyOption]>, HelpText<"Regex for the passes that need to be serialized to the output file">;
def opt_remarks_filter : Joined<["--", "-"], "plugin-opt=opt-remarks-filter=">,
  Flags<[WrapperOnlyOption]>, Alias<opt_remarks_passes>;
def opt_remarks_with_hotness : Flag<["--", "-"], "plugin-opt=opt-remarks-with-hotness">,
  Flags<[WrapperOnlyOption]>, HelpText<"Include hotness information in the optimization remarks file">;

def plugin_opt : Joined<["--", "-"], "plugin-opt=">, Flags<[WrapperOnlyOption]>,
  HelpText<"Options passed to LLVM, not including the Clang invocation. Use "
           "'--plugin-opt=--help' for a list of options.">;

def lto_newpm_passes : Joined<["--"], "lto-newpm-passes=">,
  Flags<[WrapperOnlyOption]>, HelpText<"Passes to run during LTO">;
def lto_debug_pass_manager : Flag<["--"], "lto-debug-pass-manager">,
  Flags<[WrapperOnlyOption]>,   HelpText<"Debug new pass manager">;

def save_temps : Flag<["--", "-"], "save-temps">,
  Flags<[WrapperOnlyOption]>, HelpText<"Save intermediate results">;

def relocatable : Flag<["--", "-"], "relocatable">,
  Flags<[WrapperOnlyOption]>, HelpText<"Perform a relocatable link (LTO only)">;
def r : Flag<["-"], "r">, Flags<[WrapperOnlyOption]>, Alias<relocatable>;

def whole_archive : Flag<["--", "-"], "whole-archive">,
  Flags<[WrapperOnlyOption, HelpHidden]>;
def no_whole_archive : Flag<["--", "-"], "no-whole-archive">,
  Flags<[WrapperOnlyOption, HelpHidden]>;

def mllvm : Separate<["-"], "mllvm">, Flags<[WrapperOnlyOption]>,
  MetaVarName<"<arg>">,
  HelpText<"Arguments passed to LLVM, including Clang invocations, for which "
           "the '-mllvm' prefix is preserved. Use '-mllvm --help' for a list "
           "of options.">;
def mllvm_EQ : Joined<["-"], "mllvm=">, Flags<[HelpHidden]>, Alias<mllvm>;

// Options parsed from the -mllvm and --plugin-opt= values. Having no visibility
// keeps them out of the parse of the wrapper's own command line.
def LLVMOption : OptionFlag;
def grp_llvm : OptionGroup<"llvm">, Flags<[LLVMOption]>, HelpText<"OPTIONS (after -mllvm or --plugin-opt=)">;

multiclass LLVMEq<string name, string help> {
  def NAME : Joined<["--", "-"], name # "=">, HelpText<help>;
  def : Separate<["--", "-"], name>, Alias<!cast<Joined>(NAME)>;
}

let Group = grp_llvm, Visibility = []<OptionVisibility> in {
defm load_pass_plugin : LLVMEq<"load-pass-plugin", "Load passes from plugin library">, MetaVarName<"<path>">;
defm pass_remarks_filter : LLVMEq<"pass-remarks-filter", "Only record optimization remarks from passes whose names match the given regular expression">, MetaVarName<"<regex>">;
defm pass_remarks_format : LLVMEq<"pass-remarks-format", "The format used for serializing remarks (default: YAML)">, MetaVarName<"<format>">;
defm pass_remarks_hotness_threshold : LLVMEq<"pass-remarks-hotness-threshold", "Minimum profile count required for an optimization remark to be output. Use 'auto' to apply the threshold from profile summary.">, MetaVarName<"<N or 'auto'>">, Flags<[HelpHidden]>;
defm pass_remarks_output : LLVMEq<"pass-remarks-output", "Output filename for pass remarks">, MetaVarName<"<filename>">;
def pass_remarks_with_hotness : Flag<["--", "-"], "pass-remarks-with-hotness">, Flags<[HelpHidden]>, HelpText<"With PGO, include profile count in optimization remarks">;
}

def dry_run : Flag<["--", "-"], "dry-run">, Flags<[WrapperOnlyOption]>,
  HelpText<"Print generated commands without running.">;
def assume_device_object
    : Flag<["--", "-"], "assume-device-object">,
      Flags<[WrapperOnlyOption]>,
      HelpText<
          "Assume objects have device object files, only in dry-run mode.">;
