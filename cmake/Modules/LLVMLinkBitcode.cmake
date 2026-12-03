# Link LLVM bitcode inputs (bitcode objects or static archives of bitcode
# objects) into a single LLVM IR module using llvm-link. This is used by the
# runtimes targeting GPUs, where consumers such as -mlink-builtin-bitcode expect
# a single bitcode file rather than a static archive.
#
# usage:
#  llvm_link_bitcode(target_name
#    OUTPUT <output file path>
#    INPUTS <input file path>...
#    [DEPENDS <targets or files that must be built first>...])
#
# Creates a custom target <target_name> that is part of ALL and sets its
# TARGET_FILE property to the output path. The llvm-link executable is looked
# up in LLVM_TOOLS_BINARY_DIR and cached in LLVM_LINK_EXECUTABLE, which can be
# set by the user to override it.

function(llvm_link_bitcode target_name)
  cmake_parse_arguments(ARG "" "OUTPUT" "INPUTS;DEPENDS" ${ARGN})
  if(NOT ARG_OUTPUT OR NOT ARG_INPUTS)
    message(FATAL_ERROR "llvm_link_bitcode requires OUTPUT and INPUTS")
  endif()

  find_program(LLVM_LINK_EXECUTABLE llvm-link HINTS ${LLVM_TOOLS_BINARY_DIR})
  if(NOT LLVM_LINK_EXECUTABLE)
    message(FATAL_ERROR
      "llvm-link not found in '${LLVM_TOOLS_BINARY_DIR}' or the system path; "
      "it is required to build ${ARG_OUTPUT}")
  endif()

  get_filename_component(output_name ${ARG_OUTPUT} NAME)
  add_custom_command(
    OUTPUT ${ARG_OUTPUT}
    COMMAND ${LLVM_LINK_EXECUTABLE} ${ARG_INPUTS} -o ${ARG_OUTPUT}
    DEPENDS ${LLVM_LINK_EXECUTABLE} ${ARG_DEPENDS}
    COMMENT "Linking bitcode ${output_name}"
    COMMAND_EXPAND_LISTS
    VERBATIM)
  add_custom_target(${target_name} ALL DEPENDS ${ARG_OUTPUT})
  set_target_properties(${target_name} PROPERTIES TARGET_FILE ${ARG_OUTPUT})
endfunction()
