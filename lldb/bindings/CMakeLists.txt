file(GLOB SWIG_INTERFACES interface/*.i)
file(GLOB_RECURSE SWIG_SOURCES *.swig)
file(GLOB SWIG_HEADERS
  ${LLDB_SOURCE_DIR}/include/lldb/API/*.h
  ${LLDB_SOURCE_DIR}/include/lldb/*.h
  ${LLDB_BINARY_DIR}/include/lldb/API/SBLanguages.h
)
file(GLOB SWIG_PRIVATE_HEADERS
  ${LLDB_SOURCE_DIR}/include/lldb/lldb-private*.h
)
foreach(private_header ${SWIG_PRIVATE_HEADERS})
  list(REMOVE_ITEM SWIG_HEADERS ${private_header})
endforeach()

if(LLDB_BUILD_FRAMEWORK)
  set(framework_arg --framework --target-platform Darwin)
endif()

if(${LLDB_USE_STATIC_BINDINGS})
  set(PREPARE_BINDINGS_ARGS "--use-static-binding")
else()
  set(PREPARE_BINDINGS_ARGS "--swig-executable=${SWIG_EXECUTABLE}")
endif()

if(APPLE)
  set(DARWIN_EXTRAS "-D__APPLE__")
else()
  set(DARWIN_EXTRAS "")
endif()

set(SWIG_COMMON_FLAGS
  -c++
  # Ignored warnings:
  # 361: operator! ignored.
  # 362: operator= ignored.
  # 509: Overloaded method declaration effectively ignored, shadowed by previous declaration.
  -w361,362,509
  -features autodoc
  -I${LLDB_SOURCE_DIR}/include
  -I${LLDB_BINARY_DIR}/include
  -I${CMAKE_CURRENT_SOURCE_DIR}
  ${DARWIN_EXTRAS}
)

function(create_relative_symlink swig_target dest_file output_dir output_name)
  get_filename_component(dest_file ${dest_file} ABSOLUTE)
  get_filename_component(output_dir ${output_dir} ABSOLUTE)
  file(RELATIVE_PATH rel_dest_file ${output_dir} ${dest_file})
  if(CMAKE_HOST_UNIX)
    set(LLVM_LINK_OR_COPY create_symlink)
  else()
    set(LLVM_LINK_OR_COPY copy)
  endif()
  add_custom_command(TARGET ${swig_target} POST_BUILD VERBATIM
    COMMAND ${CMAKE_COMMAND} -E ${LLVM_LINK_OR_COPY} ${rel_dest_file} ${output_name}
    WORKING_DIRECTORY ${output_dir})
endfunction()

function(add_swig_wrapper target wrapper)
  if (MSVC)
    set_property(SOURCE ${wrapper} APPEND_STRING PROPERTY COMPILE_FLAGS " /W0")
  else()
    set_property(SOURCE ${wrapper} APPEND_STRING PROPERTY COMPILE_FLAGS " -w")
  endif()
  set_source_files_properties(${wrapper} PROPERTIES GENERATED ON)
  target_sources(${target} PRIVATE ${wrapper})
endfunction()

# Add the install targets for a script language's `component`, which
# `swig_target` stages in the build tree.
function(add_swig_install_targets swig_target component)
  if(LLVM_ENABLE_IDE)
    return()
  endif()
  set(install_target install-${component})
  add_llvm_install_targets(${install_target}
                           COMPONENT ${component}
                           DEPENDS ${component})
  get_property(lldb_liblldb_tools GLOBAL PROPERTY LLDB_TOOLS_LINKING_LIBLLDB)
  foreach(suffix "" "-stripped")
    if(NOT TARGET ${install_target}${suffix})
      continue()
    endif()
    # Tools that link liblldb need the component installed alongside. The list
    # is populated by add_lldb_executable.
    foreach(tool ${lldb_liblldb_tools})
      if(TARGET install-${tool}${suffix})
        add_dependencies(install-${tool}${suffix} ${install_target}${suffix})
      endif()
    endforeach()
    # Installing liblldb copies the whole framework, including what is staged
    # into it, to where the component is installed. Stage first and install
    # the component last so neither copy races the other.
    if(LLDB_BUILD_FRAMEWORK AND TARGET install-liblldb${suffix})
      add_dependencies(install-liblldb${suffix} ${swig_target})
      add_dependencies(${install_target}${suffix} install-liblldb${suffix})
    endif()
  endforeach()
endfunction()

if (LLDB_ENABLE_PYTHON)
  add_subdirectory(python)
endif()

if (LLDB_ENABLE_LUA)
  add_subdirectory(lua)
endif()

if(NOT ${LLDB_USE_STATIC_BINDINGS})
  set(copy_static_bindings_script "${LLDB_SOURCE_DIR}/scripts/copy-static-bindings.py")
  add_custom_target(update-static-bindings
    COMMAND ${copy_static_bindings_script} ${CMAKE_BINARY_DIR}
    COMMENT "Copying the generated bindings to the static bindings directory in source."
    VERBATIM
  )
  add_dependencies(update-static-bindings swig_wrapper_python)
endif()
