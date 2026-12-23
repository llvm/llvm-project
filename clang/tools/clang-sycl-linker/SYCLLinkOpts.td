include "llvm/Option/OptParser.td"

def LinkerOnlyOption : OptionFlag;

def help : Flag<["-", "--"], "help">,
  HelpText<"Display available options (--help-hidden for more)">;

def help_hidden : Flag<["-", "--"], "help-hidden">,
  HelpText<"Display all available options">;

def verbose : Flag<["-"], "v">, HelpText<"Print verbose information">;
def version : Flag<["--"], "version">,
  HelpText<"Display the version number and exit">;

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
  Alias<library>;
def library_EQ : Joined<["--", "-"], "library=">, Flags<[HelpHidden]>,
  Alias<library>;

def whole_archive : Flag<["--", "-"], "whole-archive">,
  HelpText<"Include all archive members in the link">;
def no_whole_archive : Flag<["--", "-"], "no-whole-archive">,
  HelpText<"Disable --whole-archive for the following inputs (default state)">;

def u : JoinedOrSeparate<["-"], "u">, MetaVarName<"<symbol>">,
  HelpText<"Force undefined symbol during linking">;
def undefined : JoinedOrSeparate<["--"], "undefined">, Alias<u>;
def undefined_EQ : Joined<["--"], "undefined=">, Flags<[HelpHidden]>,
  Alias<u>;

def arch_EQ : Joined<["--", "-"], "arch=">,
              Flags<[LinkerOnlyOption]>,
              MetaVarName<"<arch>">,
              HelpText<"The device architecture">;
def code_EQ : Joined<["--", "-"], "code=">,
              Flags<[LinkerOnlyOption]>,
              MetaVarName<"<device>">,
              HelpText<"Specify a real device to compile ahead of time for. "
                       "Can be repeated. Without it, a real --arch is compiled "
                       "ahead of time and a virtual one is kept for "
                       "just-in-time compilation.">;
def no_embed_virtual_arch : Flag<["--", "-"], "no-embed-virtual-arch">,
                            Flags<[LinkerOnlyOption]>,
                            HelpText<"Drop the virtual architecture code "
                                     "from a device image compiled ahead of "
                                     "time for an Intel GPU">;
def triple_EQ : Joined<["--", "-"], "triple=">,
                Flags<[LinkerOnlyOption]>,
                MetaVarName<"<triple>">,
                HelpText<"The device target triple">;

def save_temps : Flag<["--", "-"], "save-temps">,
  Flags<[LinkerOnlyOption]>, HelpText<"Save intermediate results">;

def dry_run : Flag<["--", "-"], "dry-run">, Flags<[LinkerOnlyOption]>,
  HelpText<"Print generated commands without running.">;

def spirv_dump_device_code_EQ : Joined<["--", "-"], "spirv-dump-device-code=">,
  Flags<[LinkerOnlyOption]>,
  HelpText<"Path to the folder where the tool dumps SPIR-V device code. Other formats aren't dumped.">;

def print_linked_module : Flag<["--"], "print-linked-module">,
                          Flags<[LinkerOnlyOption]>,
                          HelpText<"Print the linked module's IR for testing">;

def backend_options_EQ : Joined<["--", "-"], "backend-options=">,
  Flags<[LinkerOnlyOption]>,
  HelpText<"Build flags for the Intel device compiler. Passed to ocloc or "
           "opencl-aot, or embedded in a device image that is compiled just in "
           "time. Can be repeated.">;

def ocloc_options_EQ : Joined<["--", "-"], "ocloc-options=">,
  Flags<[LinkerOnlyOption]>,
  HelpText<"Argument passed to ocloc for Intel GPU AOT compilation. Can be "
           "repeated.">;

def opencl_aot_options_EQ : Joined<["--", "-"], "opencl-aot-options=">,
  Flags<[LinkerOnlyOption]>,
  HelpText<"Argument passed to opencl-aot for Intel CPU AOT compilation. Can "
           "be repeated.">;

def module_split_mode_EQ : Joined<["--", "-"], "module-split-mode=">,
  Flags<[LinkerOnlyOption]>, MetaVarName<"<mode>">,
  HelpText<"SYCL device code module split mode. Valid values:\n"
           "- 'translation_unit' (default) emits one device image per translation unit that contains "
           "at least one entry point;\n"
           "- 'kernel' emits one device image per kernel function;\n"
           "- 'link_unit' emits one device image per linking unit.">;
