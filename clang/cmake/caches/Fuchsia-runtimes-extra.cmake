#===----------------------------------------------------------------------===//
#
# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for details.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===//
#
# Included via LLVM_RUNTIMES_EXTRA_CMAKE by Fuchsia-stage2.cmake when
# FUCHSIA_SDK is set. Synthesizes per-target ELF link stubs in
# FUCHSIA_<target>_STUB_DIR from the SDK's architecture-independent .ifs files
# using the host llvm-ifs tool.

set(_manifest_path "${FUCHSIA_SDK}/meta/manifest.json")
file(READ "${_manifest_path}" _sdk_manifest)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_manifest_path}")

set(_ifs_files)
string(JSON _parts_len LENGTH "${_sdk_manifest}" "parts")
if(_parts_len GREATER 0)
  math(EXPR _parts_max "${_parts_len} - 1")
  foreach(_part_idx RANGE ${_parts_max})
    string(JSON _part_type GET "${_sdk_manifest}" "parts" ${_part_idx} "type")
    string(JSON _part_meta GET "${_sdk_manifest}" "parts" ${_part_idx} "meta")

    if(_part_type STREQUAL "sysroot")
      set(_meta_path "${FUCHSIA_SDK}/${_part_meta}")
      file(READ "${_meta_path}" _sysroot_meta)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_meta_path}")

      string(JSON _ifs_len LENGTH "${_sysroot_meta}" "ifs_files")
      if(_ifs_len GREATER 0)
        math(EXPR _ifs_max "${_ifs_len} - 1")
        foreach(_i RANGE ${_ifs_max})
          string(JSON _ifs_rel GET "${_sysroot_meta}" "ifs_files" ${_i})
          list(APPEND _ifs_files "${_ifs_rel}")
        endforeach()
      endif()
    elseif(_part_type STREQUAL "cc_prebuilt_library")
      set(_meta_path "${FUCHSIA_SDK}/${_part_meta}")
      file(READ "${_meta_path}" _lib_meta)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_meta_path}")

      string(JSON _lib_format ERROR_VARIABLE _fmt_err GET "${_lib_meta}" "format")
      if(NOT _fmt_err AND _lib_format STREQUAL "shared")
        string(JSON _lib_ifs GET "${_lib_meta}" "ifs")
        list(APPEND _ifs_files "${_lib_ifs}")
      endif()
    endif()
  endforeach()
endif()

set(_stub_specs)
foreach(_ifs_rel IN LISTS _ifs_files)
  set(_ifs_abs "${FUCHSIA_SDK}/${_ifs_rel}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ifs_abs}")
  file(STRINGS "${_ifs_abs}" _soname_lines REGEX "^SoName:[ \t]+" LIMIT_COUNT 1)
  if(NOT _soname_lines)
    message(FATAL_ERROR "No SoName field found in ${_ifs_abs}")
  endif()
  string(REGEX REPLACE "^SoName:[ \t]+([^ \t\r\n]+).*$" "\\1" _soname "${_soname_lines}")
  list(APPEND _stub_specs "${_ifs_abs}|${_soname}")
endforeach()

foreach(_target IN LISTS FUCHSIA_TARGETS)
  set(_stub_dir "${FUCHSIA_${_target}_STUB_DIR}")
  file(MAKE_DIRECTORY "${_stub_dir}")

  # Minimal startfile and POSIX library redirect linker scripts so -B/-L on the
  # stub directory satisfies configure-time link checks without using any
  # architecture-specific binaries from the SDK sysroot.
  file(CONFIGURE OUTPUT "${_stub_dir}/Scrt1.o"
    CONTENT "_start = 0;\n"
    NEWLINE_STYLE LF)
  foreach(_redir_lib dl m pthread rt)
    file(CONFIGURE OUTPUT "${_stub_dir}/lib${_redir_lib}.so"
      CONTENT "INPUT(AS_NEEDED(libc.so))\n"
      NEWLINE_STYLE LF)
  endforeach()

  set(_target_stub_outputs)
  foreach(_spec IN LISTS _stub_specs)
    string(REPLACE "|" ";" _spec_parts "${_spec}")
    list(GET _spec_parts 0 _ifs_abs)
    list(GET _spec_parts 1 _soname)
    set(_out_so "${_stub_dir}/${_soname}")
    add_custom_command(
      OUTPUT "${_out_so}"
      COMMAND "${llvm_ifs_exe}"
        --input-format=IFS
        "--target=${_target}"
        --write-if-changed
        "--output-elf=${_out_so}"
        "${_ifs_abs}"
      DEPENDS ${llvm_ifs_target} "${_ifs_abs}"
      COMMENT "Generating ${_target} ELF link stub ${_soname}"
      VERBATIM
    )
    list(APPEND _target_stub_outputs "${_out_so}")
  endforeach()

  add_custom_target(fuchsia-sdk-stubs-${_target} DEPENDS ${_target_stub_outputs})
  set_target_properties(fuchsia-sdk-stubs-${_target} PROPERTIES FOLDER "Runtimes")

  list(APPEND BUILTINS_${_target}_DEPENDS fuchsia-sdk-stubs-${_target})
  list(APPEND RUNTIMES_${_target}_DEPENDS fuchsia-sdk-stubs-${_target})
endforeach()
