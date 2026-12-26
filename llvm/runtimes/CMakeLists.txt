# TODO: This file assumes the Clang toolchain so it'd be better if it lived in
# Clang, except there already is clang/runtime directory which contains
# similar although simpler functionality. We should figure out how to merge
# the two files.

set(COMMON_CMAKE_ARGS "-DHAVE_LLVM_LIT=ON;-DCLANG_RESOURCE_DIR=${CLANG_RESOURCE_DIR};-DLLVM_LIBDIR_SUFFIX=${LLVM_LIBDIR_SUFFIX}")
if(APPLE AND CMAKE_OSX_SYSROOT AND (LLVM_TARGET_TRIPLE STREQUAL LLVM_HOST_TRIPLE))
  # Only propagate the host sysroot for native runtimes builds.
  list(APPEND RUNTIMES_CMAKE_ARGS "-DCMAKE_OSX_SYSROOT=${CMAKE_OSX_SYSROOT}")
endif()
foreach(proj ${LLVM_ENABLE_RUNTIMES})
  string(TOUPPER "${proj}" canon_name)
  STRING(REGEX REPLACE "-" "_" canon_name ${canon_name})
  if(NOT LLVM_EXTERNAL_${canon_name}_SOURCE_DIR)
    set(LLVM_EXTERNAL_${canon_name}_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../${proj}")
  endif()
  set(proj_dir "${LLVM_EXTERNAL_${canon_name}_SOURCE_DIR}")
  if(NOT IS_DIRECTORY ${proj_dir} OR NOT EXISTS ${proj_dir}/CMakeLists.txt)
    message(FATAL_ERROR "LLVM_ENABLE_RUNTIMES requests ${proj} but directory not found: ${proj_dir}")
  endif()
  list(APPEND runtimes ${proj_dir})
  list(APPEND RUNTIMES_CMAKE_ARGS
    "-DLLVM_EXTERNAL_${canon_name}_SOURCE_DIR=${LLVM_EXTERNAL_${canon_name}_SOURCE_DIR}")
endforeach()

function(get_compiler_rt_path path)
  set(all_runtimes ${runtimes})
  foreach(name ${LLVM_RUNTIME_TARGETS})
    foreach(proj ${RUNTIMES_${name}_LLVM_ENABLE_RUNTIMES})
      set(proj_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../${proj}")
      if(IS_DIRECTORY ${proj_dir} AND EXISTS ${proj_dir}/CMakeLists.txt)
        list(APPEND all_runtimes ${proj_dir})
      endif()
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES all_runtimes)
  foreach(entry ${all_runtimes})
    get_filename_component(projName ${entry} NAME)
    if("${projName}" MATCHES "compiler-rt")
      set(${path} ${entry} PARENT_SCOPE)
      return()
    endif()
  endforeach()

  # If LLVM_BUILTIN_TARGETS is specified, we still need
  # to locate the compiler-rt runtime to be able to build builtins.
  # This supports bootstrapping builtins without compiler-rt.
  if (LLVM_BUILTIN_TARGETS)
    set(${path} "${CMAKE_CURRENT_SOURCE_DIR}/../../compiler-rt" PARENT_SCOPE)
  endif()
endfunction()

include(LLVMExternalProjectUtils)

if(NOT LLVM_BUILD_RUNTIMES)
  set(EXTRA_ARGS EXCLUDE_FROM_ALL)
endif()

function(check_apple_target triple builtin_or_runtime)
  set(error "\
compiler-rt for Darwin builds for all platforms and architectures using a \
single configuration. Specify only a single darwin triple (e.g. x86_64-apple-darwin) \
in your targets list (and not a triple for a specific platform such as macos). \
You can use variables such as COMPILER_RT_ENABLE_IOS and DARWIN_ios_ARCHS to \
control the specific platforms and architectures to build.")

  set(seen_property ${builtin_or_runtime}_darwin_triple_seen)
  string(REPLACE "-" ";" triple_components ${triple})
  foreach(component ${triple_components})
    string(TOLOWER "${component}" component_lower)
    if(component_lower MATCHES "^darwin")
      get_property(darwin_triple_seen GLOBAL PROPERTY ${seen_property})
      if(darwin_triple_seen)
        message(FATAL_ERROR "${error}")
      endif()
      set_property(GLOBAL PROPERTY ${seen_property} YES)
      if(NOT RUNTIMES_BUILD_ALLOW_DARWIN)
        message(FATAL_ERROR "\
${error} Set RUNTIMES_BUILD_ALLOW_DARWIN to allow a single darwin triple.")
      endif()
    elseif(component_lower MATCHES "^ios|^macos|^tvos|^watchos")
      message(FATAL_ERROR "${error}")
    endif()
  endforeach()
endfunction()

macro(set_enable_per_target_runtime_dir)
  # May have been set by llvm/CMakeLists.txt.
  if (NOT DEFINED LLVM_ENABLE_PER_TARGET_RUNTIME_DIR)
    set(LLVM_ENABLE_PER_TARGET_RUNTIME_DIR ON)
  endif()
endmacro()

macro(append_passthrough_options out type names)
  get_cmake_property(variable_names VARIABLES)

  # Support multiple names for layering (e.g. multilibs).
  foreach(name IN ITEMS ${names})
    foreach(variable_name ${variable_names})
      string(FIND "${variable_name}" "${type}_${name}_" found)

      if(found EQUAL 0)
        string(REPLACE "${type}_${name}_" "" new_name ${variable_name})

        if(new_name STREQUAL CACHE_FILES)
          foreach(cache IN LISTS ${variable_name})
            list(APPEND ${out} -C ${cache})
          endforeach()
        else()
          # Type is important for cache variables.
          # For example PATH variables will be made relative to CMAKE_BINARY_DIR
          # at the point of set(CACHE) if the type isn't passed along.
          get_property(variable_type CACHE ${variable_name} PROPERTY TYPE)
          if(variable_type AND NOT variable_type STREQUAL "UNINITIALIZED")
            string(APPEND new_name ":${variable_type}")
          endif()

          string(REPLACE ";" "|" new_value "${${variable_name}}")
          list(APPEND ${out} "-D${new_name}=${new_value}")
        endif()
      endif()
    endforeach()
  endforeach()
endmacro()

# Wire build-order dependencies on flang for targets that invoke it. This
# allows us to configure the runtimes without first building flang. Attaches the
# flang dependency to the main build target, any fortran module file builds,
# like 'install-libomp-mod' or `install-flang-rt-mod', and the test targets
# that build those modules or compile Fortran, like 'check-flang-rt' or
# 'runtimes-test-depends'.
function(add_flang_mod_deps build_target)
  if(NOT TARGET flang)
    return ()
  endif ()

  if(TARGET ${build_target})
    add_dependencies(${build_target} flang)
  endif()
  foreach(tgt IN LISTS ARGN)
    if(tgt MATCHES "-mod($|-)" OR
       tgt MATCHES "check-(flang-rt|openmp|offload)($|-)" OR
       tgt MATCHES "^runtimes-test-depends($|-)")
      if(TARGET ${tgt})
        add_dependencies(${tgt} flang)
      endif()
    endif()
  endforeach()
endfunction()

function(builtin_default_target compiler_rt_path)
  cmake_parse_arguments(ARG "" "" "DEPENDS" ${ARGN})

  set_enable_per_target_runtime_dir()

  llvm_ExternalProject_Add(builtins
                           ${compiler_rt_path}/lib/builtins
                           DEPENDS ${ARG_DEPENDS}
                           CMAKE_ARGS -DLLVM_LIBRARY_OUTPUT_INTDIR=${LLVM_LIBRARY_DIR}
                                      -DLLVM_RUNTIME_OUTPUT_INTDIR=${LLVM_TOOLS_BINARY_DIR}
                                      -DLLVM_DEFAULT_TARGET_TRIPLE=${LLVM_TARGET_TRIPLE}
                                      -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=${LLVM_ENABLE_PER_TARGET_RUNTIME_DIR}
                                      -DLLVM_CMAKE_DIR=${CMAKE_BINARY_DIR}
                                      -DCMAKE_C_COMPILER_WORKS=ON
                                      -DCMAKE_CXX_COMPILER_WORKS=ON
                                      -DCMAKE_ASM_COMPILER_WORKS=ON
                                      ${COMMON_CMAKE_ARGS}
                                      ${BUILTINS_CMAKE_ARGS}
                           PASSTHROUGH_PREFIXES COMPILER_RT
                                                DARWIN
                                                SANITIZER
                           USE_TOOLCHAIN
                           TARGET_TRIPLE ${LLVM_TARGET_TRIPLE}
                           FOLDER "compiler-rt"
                           ${EXTRA_ARGS})
endfunction()

function(builtin_register_target compiler_rt_path name)
  cmake_parse_arguments(ARG "" "" "DEPENDS;CMAKE_ARGS;EXTRA_ARGS" ${ARGN})

  set(${name}_extra_args ${ARG_CMAKE_ARGS})
  append_passthrough_options(${name}_extra_args BUILTINS ${name})

  llvm_ExternalProject_Add(builtins-${name}
                           ${compiler_rt_path}/lib/builtins
                           DEPENDS ${ARG_DEPENDS}
                           CMAKE_ARGS -DLLVM_LIBRARY_OUTPUT_INTDIR=${LLVM_LIBRARY_DIR}
                                      -DLLVM_RUNTIME_OUTPUT_INTDIR=${LLVM_TOOLS_BINARY_DIR}
                                      -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=ON
                                      -DLLVM_CMAKE_DIR=${CMAKE_BINARY_DIR}
                                      -DCMAKE_C_COMPILER_WORKS=ON
                                      -DCMAKE_CXX_COMPILER_WORKS=ON
                                      -DCMAKE_ASM_COMPILER_WORKS=ON
                                      -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON
                                      ${COMMON_CMAKE_ARGS}
                                      ${${name}_extra_args}
                           USE_TOOLCHAIN
                           FOLDER "compiler-rt"
                           ${EXTRA_ARGS} ${ARG_EXTRA_ARGS})
endfunction()

# If compiler-rt is present we need to build the builtin libraries first. This
# is required because the other runtimes need the builtin libraries present
# before the just-built compiler can pass the configuration tests.
get_compiler_rt_path(compiler_rt_path)
if(compiler_rt_path)
  # If the user did not specify the targets infer them from the runtimes.
  set(builtin_targets ${LLVM_BUILTIN_TARGETS})
  if(NOT builtin_targets)
    if("compiler-rt" IN_LIST LLVM_ENABLE_RUNTIMES)
      list(APPEND builtin_targets "default")
    endif()
    foreach(name ${LLVM_RUNTIME_TARGETS})
      if("compiler-rt" IN_LIST RUNTIMES_${name}_LLVM_ENABLE_RUNTIMES)
        list(APPEND builtin_targets ${name})
      endif()
    endforeach()
  endif()
  if("default" IN_LIST builtin_targets)
    builtin_default_target(${compiler_rt_path}
      DEPENDS clang-resource-headers)
    list(REMOVE_ITEM builtin_targets "default")
  else()
    add_custom_target(builtins)
    add_custom_target(install-builtins)
    add_custom_target(install-builtins-stripped)
    set_target_properties(
      builtins install-builtins install-builtins-stripped
      PROPERTIES FOLDER "compiler-rt"
    )
  endif()

  foreach(target ${builtin_targets})
    check_apple_target(${target} builtin)

    # builtins-spirv64* targets will invoke llvm-link to combine all
    # bitcode from static archive library into libclang_rt.builtins.bc.
    # Need to add dependency on llvm-link for it.
    set(builtin_deps clang-resource-headers)
    if(target MATCHES "^spirv64" AND TARGET llvm-link)
      list(APPEND builtin_deps llvm-link)
    endif()
    builtin_register_target(${compiler_rt_path} ${target}
      DEPENDS ${builtin_deps}
      CMAKE_ARGS -DLLVM_DEFAULT_TARGET_TRIPLE=${target}
      EXTRA_ARGS TARGET_TRIPLE ${target})

    add_dependencies(builtins builtins-${target})
    add_dependencies(install-builtins install-builtins-${target})
    add_dependencies(install-builtins-stripped install-builtins-${target}-stripped)
  endforeach()
  set(builtins_dep builtins)
  # We don't need to depend on the builtins if we're building instrumented
  # because the next stage will use the same compiler used to build this stage.
  if(NOT LLVM_BUILD_INSTRUMENTED AND CLANG_ENABLE_BOOTSTRAP)
    add_dependencies(clang-bootstrap-deps builtins)
  endif()
endif()

function(_get_runtime_name name out_var)
  string(FIND ${name} "lib" idx)
  if(idx EQUAL 0 AND NOT (${name} STREQUAL "libc" OR ${name} STREQUAL "libclc"))
    string(SUBSTRING ${name} 3 -1 name)
  endif()
  set(${out_var} ${name} PARENT_SCOPE)
endfunction()

# Create a list with the names of all the runtime projects in all uppercase and
# with dashes turned to underscores. This gives us the CMake variable `prefixes`
# for all variables that will apply to runtimes.
foreach(entry ${runtimes})
  get_filename_component(name ${entry} NAME)
  string(REPLACE "-" "_" canon_name ${name})
  string(TOUPPER ${canon_name} canon_name)
  list(APPEND prefixes ${canon_name})
  if(canon_name STREQUAL "OPENMP")
    list(APPEND prefixes "LIBOMP" "LIBOMPTARGET")
  endif()
  # Add LIBOMPTARGET for offload so LIBOMPTARGET_* options are forwarded.
  # Note that the LIBOMPTARGET_* prefix was inherited from OpenMP's CMake setup.
  if(canon_name STREQUAL "OFFLOAD")
    list(APPEND prefixes "LIBOMPTARGET")
  endif()
  # Many compiler-rt options start with SANITIZER_ and DARWIN_ rather than
  # COMPILER_RT_, so when compiler-rt is enabled, consider both.
  if(canon_name STREQUAL "COMPILER_RT")
    list(APPEND prefixes SANITIZER DARWIN)
  endif()
  if(canon_name STREQUAL "LIBC")
    list(APPEND prefixes "LLVM_LIBC")
    list(APPEND prefixes "LIBC_")
  endif()

  _get_runtime_name(${name} name)
  list(APPEND RUNTIME_NAMES ${name})
endforeach()

function(runtime_default_target)
  cmake_parse_arguments(ARG "" "" "DEPENDS;CMAKE_ARGS;PREFIXES;EXTRA_ARGS" ${ARGN})

  include(${LLVM_BINARY_DIR}/runtimes/Components.cmake OPTIONAL)
  set(SUB_CHECK_TARGETS ${SUB_CHECK_TARGETS} PARENT_SCOPE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${LLVM_BINARY_DIR}/runtimes/Components.cmake)

  foreach(runtime_name ${RUNTIME_NAMES})
    list(APPEND extra_targets
      ${runtime_name}
      install-${runtime_name}
      install-${runtime_name}-stripped)
    if(LLVM_INCLUDE_TESTS)
      list(APPEND test_targets check-${runtime_name})
    endif()
  endforeach()
  foreach(component ${LLVM_RUNTIME_DISTRIBUTION_COMPONENTS})
    if(NOT ${component} IN_LIST SUB_COMPONENTS)
      list(APPEND extra_targets install-${component} install-${component}-stripped)
    endif()
  endforeach()
  if ("openmp" IN_LIST LLVM_ENABLE_RUNTIMES)
    # The target libomp-mod is a dependee of check-flang needed to run its
    # OpenMP tests. install-libomp-mod is a separate distribution component
    # so that install-openmp does not require building flang.
    list(APPEND extra_targets "libomp-mod")
    list(APPEND extra_targets "install-libomp-mod")
    list(APPEND extra_targets "install-libomp-mod-stripped")

    # Let the "doxygen" build target also build openmp's doxygen, just like
    # "check" and "install" also apply to the runtimes builds.
    # TODO: Generalize for all runtimes, but currently openmp is the only
    #       runtime that has a doxygen target.
    if (LLVM_ENABLE_DOXYGEN)
      list(APPEND extra_targets "doxygen-openmp")
      if (TARGET doxygen)
        add_dependencies(doxygen doxygen-openmp)
      endif ()
    endif ()
  endif ()
  if ("flang-rt" IN_LIST LLVM_ENABLE_RUNTIMES)
    # The target flang-rt-mod is a dependee of check-flang. install-flang-rt-mod
    # is a separate distribution component so that install-flang-rt does not
    # require building flang.
    list(APPEND extra_targets "flang-rt-mod")
    list(APPEND extra_targets "install-flang-rt-mod")
    list(APPEND extra_targets "install-flang-rt-mod-stripped")
  endif ()
  if ("libc" IN_LIST LLVM_ENABLE_RUNTIMES AND
      (LLVM_LIBC_ENABLE_LINTING OR LLVM_LIBC_CLANG_TIDY))
    # Expose libc-lint on top-level bootstrapping builds.
    list(APPEND extra_targets "libc-lint")
  endif ()

  if(LLVM_INCLUDE_TESTS)
    set_property(GLOBAL APPEND PROPERTY LLVM_ALL_LIT_TESTSUITES "@${LLVM_BINARY_DIR}/runtimes/runtimes-bins/lit.tests")
    list(APPEND test_targets runtimes-test-depends check-runtimes check-builtins)
    list(APPEND ARG_CMAKE_ARGS "-DCOMPILER_RT_TEST_EXTERNAL_BUILTINS=ON")
  endif()

  set_enable_per_target_runtime_dir()

  llvm_ExternalProject_Add(runtimes
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtimes
                           DEPENDS ${ARG_DEPENDS}
                           # Builtins were built separately above
                           CMAKE_ARGS -DCOMPILER_RT_BUILD_BUILTINS=Off
                                      -DLLVM_INCLUDE_TESTS=${LLVM_INCLUDE_TESTS}
                                      -DLLVM_DEFAULT_TARGET_TRIPLE=${LLVM_TARGET_TRIPLE}
                                      -DLLVM_ENABLE_PROJECTS_USED=${LLVM_ENABLE_PROJECTS_USED}
                                      -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=${LLVM_ENABLE_PER_TARGET_RUNTIME_DIR}
                                      -DLLVM_BUILD_TOOLS=${LLVM_BUILD_TOOLS}
                                      -DLLVM_ENABLE_DOXYGEN=${LLVM_ENABLE_DOXYGEN}
                                      -DCMAKE_C_COMPILER_WORKS=ON
                                      -DCMAKE_CXX_COMPILER_WORKS=ON
                                      -DCMAKE_Fortran_COMPILER_WORKS=ON
                                      -DCMAKE_ASM_COMPILER_WORKS=ON
                                      ${COMMON_CMAKE_ARGS}
                                      ${RUNTIMES_CMAKE_ARGS}
                                      ${ARG_CMAKE_ARGS}
                           PASSTHROUGH_PREFIXES LLVM_ENABLE_RUNTIMES
                                                LLVM_USE_LINKER
                                                CUDA CMAKE_CUDA # For runtimes that may look for the CUDA compiler and/or SDK (libc, offload, flang-rt)
                                                FLANG_RUNTIME # Shared between Flang and Flang-RT
                                                ${ARG_PREFIXES}
                           EXTRA_TARGETS ${extra_targets}
                                         ${test_targets}
                                         ${SUB_COMPONENTS}
                                         ${SUB_CHECK_TARGETS}
                                         ${SUB_INSTALL_TARGETS}
                           USE_TOOLCHAIN
                           TARGET_TRIPLE ${LLVM_TARGET_TRIPLE}
                           FOLDER "Runtimes"
                           ${EXTRA_ARGS} ${ARG_EXTRA_ARGS})

  add_flang_mod_deps(runtimes-build ${extra_targets} ${test_targets})
endfunction()

# runtime_register_target(name)
#   Utility function to register external runtime target.
function(runtime_register_target name)
  cmake_parse_arguments(ARG "" "BASE_NAME" "DEPENDS;CMAKE_ARGS;EXTRA_ARGS" ${ARGN})
  include(${LLVM_BINARY_DIR}/runtimes/${name}/Components.cmake OPTIONAL)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${LLVM_BINARY_DIR}/runtimes/${name}/Components.cmake)

  set(runtime_names ${RUNTIME_NAMES})
  foreach(_name IN ITEMS ${ARG_BASE_NAME} ${name})
    if(RUNTIMES_${_name}_LLVM_ENABLE_RUNTIMES)
      set(runtime_names)
      foreach(entry ${RUNTIMES_${_name}_LLVM_ENABLE_RUNTIMES})
        _get_runtime_name(${entry} runtime_name)
        list(APPEND runtime_names ${runtime_name})
      endforeach()
    endif()
  endforeach()

  set(${name}_runtime_targets)
  foreach(runtime_name ${runtime_names})
    set(${runtime_name}-${name} ${runtime_name})
    set(install-${runtime_name}-${name} install-${runtime_name})
    set(install-${runtime_name}-${name}-stripped install-${runtime_name}-stripped)
    list(APPEND ${name}_runtime_targets ${runtime_name}-${name})
    list(APPEND ${name}_extra_targets ${runtime_name}-${name} install-${runtime_name}-${name} install-${runtime_name}-${name}-stripped)
    if(LLVM_INCLUDE_TESTS)
      set(check-${runtime_name}-${name} check-${runtime_name} )
      list(APPEND ${name}_test_targets check-${runtime_name}-${name})
    endif()
  endforeach()

  set(_target_libc_linting "${LLVM_LIBC_ENABLE_LINTING}")
  set(_target_libc_clang_tidy "${LLVM_LIBC_CLANG_TIDY}")
  foreach(_scope IN ITEMS ${ARG_BASE_NAME} ${name})
    if(DEFINED RUNTIMES_${_scope}_LLVM_LIBC_ENABLE_LINTING)
      set(_target_libc_linting "${RUNTIMES_${_scope}_LLVM_LIBC_ENABLE_LINTING}")
    endif()
    if(DEFINED RUNTIMES_${_scope}_LLVM_LIBC_CLANG_TIDY)
      set(_target_libc_clang_tidy "${RUNTIMES_${_scope}_LLVM_LIBC_CLANG_TIDY}")
    endif()
  endforeach()
  if("libc" IN_LIST runtime_names AND
     (_target_libc_linting OR _target_libc_clang_tidy))
    set(libc-lint-${name} libc-lint)
    list(APPEND ${name}_extra_targets libc-lint-${name})
  endif()

  foreach(component IN LISTS SUB_COMPONENTS)
    set(${component}-${name} ${component})
    list(APPEND ${name}_extra_targets ${component}-${name})
  endforeach()

  foreach(target IN LISTS SUB_INSTALL_TARGETS)
    set(${target}-${name} ${target})
    set(${target}-${name}-stripped ${target}-stripped)
    list(APPEND ${name}_extra_targets ${target}-${name} ${target}-${name}-stripped)
  endforeach()

  foreach(component ${LLVM_RUNTIME_DISTRIBUTION_COMPONENTS})
    if(NOT component IN_LIST SUB_COMPONENTS)
      set(${component}-${name} ${component})
      set(install-${component}-${name} install-${component})
      set(install-${component}-${name}-stripped install-${component}-stripped)
      list(APPEND ${name}_extra_targets ${component}-${name} install-${component}-${name} install-${component}-${name}-stripped)
    endif()
  endforeach()

  if(LLVM_INCLUDE_TESTS)
    set_property(GLOBAL APPEND PROPERTY LLVM_ALL_LIT_TESTSUITES "@${LLVM_BINARY_DIR}/runtimes/runtimes-${name}-bins/lit.tests")
    set(runtimes-test-depends-${name} runtimes-test-depends)
    set(check-runtimes-${name} check-runtimes)
    list(APPEND ${name}_test_targets runtimes-test-depends-${name} check-runtimes-${name})
    list(APPEND test_targets ${${name}_test_targets})

    set(component_check_targets)
    foreach(component IN LISTS LLVM_RUNTIME_DISTRIBUTION_COMPONENTS)
      if(NOT "check-${component}" IN_LIST SUB_CHECK_TARGETS)
        list(APPEND component_check_targets "check-${component}")
      endif()
    endforeach()

    foreach(target IN LISTS SUB_CHECK_TARGETS component_check_targets)
      set(${target}-${name} ${target})
      list(APPEND ${name}_test_targets ${target}-${name})
      list(APPEND test_targets ${target}-${name})
    endforeach()

    # If a builtins-${name} target exists, we'll test those builtins
    # with this runtimes build
    if(TARGET builtins-${name})
      list(APPEND ARG_CMAKE_ARGS "-DCOMPILER_RT_TEST_EXTERNAL_BUILTINS=ON")
      set(check-builtins-${name} check-builtins)
      list(APPEND ${name}_test_targets check-builtins-${name})
      list(APPEND test_targets check-builtins-${name})
    endif()
    set(test_targets "${test_targets}" PARENT_SCOPE)
  endif()

  set(${name}_extra_args ${ARG_CMAKE_ARGS})
  string(REPLACE ";" "|" LLVM_ENABLE_RUNTIMES_PASSTHROUGH "${LLVM_ENABLE_RUNTIMES}")
  list(APPEND ${name}_extra_args -DLLVM_ENABLE_RUNTIMES=${LLVM_ENABLE_RUNTIMES_PASSTHROUGH})
  list(APPEND ${name}_extra_args -DLLVM_USE_LINKER=${LLVM_USE_LINKER})
  if("libc" IN_LIST runtime_names)
    if(LLVM_LIBC_ENABLE_LINTING)
      list(APPEND ${name}_extra_args -DLLVM_LIBC_ENABLE_LINTING=ON)
    endif()
    if(LLVM_LIBC_CLANG_TIDY)
      list(APPEND ${name}_extra_args -DLLVM_LIBC_CLANG_TIDY=${LLVM_LIBC_CLANG_TIDY})
    endif()
  endif()
  append_passthrough_options(${name}_extra_args RUNTIMES "${ARG_BASE_NAME};${name}")

  set_enable_per_target_runtime_dir()

  llvm_ExternalProject_Add(runtimes-${name}
                           ${CMAKE_CURRENT_SOURCE_DIR}/../../runtimes
                           DEPENDS ${ARG_DEPENDS}
                           # Builtins were built separately above
                           CMAKE_ARGS -DCOMPILER_RT_BUILD_BUILTINS=OFF
                                      -DLLVM_INCLUDE_TESTS=${LLVM_INCLUDE_TESTS}
                                      -DLLVM_ENABLE_PROJECTS_USED=${LLVM_ENABLE_PROJECTS_USED}
                                      -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=${LLVM_ENABLE_PER_TARGET_RUNTIME_DIR}
                                      -DCMAKE_C_COMPILER_WORKS=ON
                                      -DCMAKE_CXX_COMPILER_WORKS=ON
                                      -DCMAKE_Fortran_COMPILER_WORKS=ON
                                      -DCMAKE_ASM_COMPILER_WORKS=ON
                                      -DCOMPILER_RT_DEFAULT_TARGET_ONLY=ON
                                      -DLLVM_RUNTIMES_TARGET=${name}
                                      ${COMMON_CMAKE_ARGS}
                                      ${${name}_extra_args}
                           EXTRA_TARGETS ${${name}_extra_targets}
                                         ${${name}_test_targets}
                           USE_TOOLCHAIN
                           FOLDER "Runtimes"
                           ${EXTRA_ARGS} ${ARG_EXTRA_ARGS})

  add_dependencies(runtimes runtimes-${name})
  add_dependencies(runtimes-configure runtimes-${name}-configure)
  add_dependencies(install-runtimes install-runtimes-${name})
  add_dependencies(install-runtimes-stripped install-runtimes-${name}-stripped)
  if(LLVM_INCLUDE_TESTS)
    add_dependencies(check-runtimes check-runtimes-${name})
    add_dependencies(runtimes-test-depends runtimes-test-depends-${name})
    if(TARGET builtins-${name})
      add_dependencies(check-builtins check-builtins-${name})
    endif()

    foreach(runtime_name ${runtime_names})
      if(TARGET check-${runtime_name}-${name})
        if(NOT TARGET check-${runtime_name})
          add_custom_target(check-${runtime_name})
        endif()
        add_dependencies(check-${runtime_name} check-${runtime_name}-${name})
      endif()
    endforeach()
  endif()
  foreach(runtime_name ${runtime_names})
    if(NOT TARGET ${runtime_name})
      add_custom_target(${runtime_name})
      set_target_properties(${runtime_name} PROPERTIES FOLDER "${runtime_name}")
    endif()
    add_dependencies(${runtime_name} ${runtime_name}-${name})
    if(NOT TARGET install-${runtime_name})
      add_custom_target(install-${runtime_name})
      set_target_properties(install-${runtime_name} PROPERTIES FOLDER "${runtime_name}")
    endif()
    add_dependencies(install-${runtime_name} install-${runtime_name}-${name})
    if(NOT TARGET install-${runtime_name}-stripped)
      add_custom_target(install-${runtime_name}-stripped)
      set_target_properties(install-${runtime_name} PROPERTIES FOLDER "${runtime_name}")
    endif()
    add_dependencies(install-${runtime_name}-stripped install-${runtime_name}-${name}-stripped)
  endforeach()
  if(TARGET libc-lint-${name})
    if(NOT TARGET libc-lint)
      add_custom_target(libc-lint)
      set_target_properties(libc-lint PROPERTIES FOLDER "libc")
    endif()
    add_dependencies(libc-lint libc-lint-${name})
  endif()
  foreach(component ${LLVM_RUNTIME_DISTRIBUTION_COMPONENTS})
    add_dependencies(${component} ${component}-${name})
    add_dependencies(install-${component} install-${component}-${name})
    add_dependencies(install-${component}-stripped install-${component}-${name}-stripped)
  endforeach()

  add_flang_mod_deps(runtimes-${name}-build ${${name}_extra_targets})
  set(${name}_runtime_targets ${${name}_runtime_targets} PARENT_SCOPE)
endfunction()

# Check if we have any runtimes to build.
if(runtimes)
  set(build_runtimes TRUE)
endif()
foreach(name ${LLVM_RUNTIME_TARGETS})
  if(RUNTIMES_${name}_LLVM_ENABLE_RUNTIMES)
    set(build_runtimes TRUE)
  endif()
endforeach()

if(build_runtimes)
  # Create a runtimes target that uses this file as its top-level CMake file.
  # The runtimes target is a configuration of all the runtime libraries
  # together in a single CMake invocation.
  set(extra_deps "")
  set(extra_cmake_args "")
  set(extra_args "")

  if(LLVM_INCLUDE_TESTS)
    foreach(dep FileCheck
                clang
                flang-lazy
                count
                lld
                lli
                llvm-cov
                llvm-lto
                llvm-jitlink
                llvm-nm
                llvm-strip
                llvm-objdump
                llvm-profdata
                llvm-readobj
                llvm-size
                llvm-symbolizer
                llvm-xray
                llvm-offload-binary
                llvm-gpu-loader
                not
                obj2yaml
                opt
                sancov
                sanstats
                llvm_gtest_main
                llvm_gtest
                split-file)
      if(TARGET ${dep})
        list(APPEND extra_deps ${dep})
      endif()
    endforeach()
    if(WIN32)
      list(APPEND extra_deps KillTheDoctor)
    endif()
  endif()

  # Forward user-provided system configuration to runtimes for requirement introspection.
  # These are lists, so their separators have to survive being passed on the
  # sub-build's command line; an unescaped ';' would split them into separate
  # arguments.
  # CMAKE_PREFIX_PATH is the search path for CMake packages.
  if(CMAKE_PREFIX_PATH)
    string(JOIN "$<SEMICOLON>" escaped_prefix_path ${CMAKE_PREFIX_PATH})
    list(APPEND extra_cmake_args "-DCMAKE_PREFIX_PATH=${escaped_prefix_path}")
  endif()
  # CMAKE_PROGRAM_PATH is the search path for executables such as python.
  if(CMAKE_PROGRAM_PATH)
    string(JOIN "$<SEMICOLON>" escaped_program_path ${CMAKE_PROGRAM_PATH})
    list(APPEND extra_cmake_args "-DCMAKE_PROGRAM_PATH=${escaped_program_path}")
  endif()

  set(libclc_enabled FALSE)
  if("libclc" IN_LIST LLVM_ENABLE_RUNTIMES)
    set(libclc_enabled TRUE)
  else()
    foreach(target ${LLVM_RUNTIME_TARGETS})
      if("libclc" IN_LIST RUNTIMES_${target}_LLVM_ENABLE_RUNTIMES)
        set(libclc_enabled TRUE)
        break()
      endif()
    endforeach()
  endif()
  if(libclc_enabled)
    foreach(dep clang llvm-link opt llvm-ar llvm-ranlib llvm-spirv)
      if(TARGET ${dep})
        list(APPEND extra_deps ${dep})
      endif()
    endforeach()
    # Pass the location of LLVM tools to the runtime build so libclc can find them
    if (LLVM_NATIVE_TOOL_DIR)
      list(APPEND extra_cmake_args "-DLLVM_NATIVE_TOOL_DIR=${LLVM_NATIVE_TOOL_DIR}")
    else()
      list(APPEND extra_cmake_args "-DLLVM_NATIVE_TOOL_DIR=${LLVM_RUNTIME_OUTPUT_INTDIR}")
    endif()
  endif()
  if("compiler-rt" IN_LIST LLVM_ENABLE_RUNTIMES)
    # Tools needed to build the internal symbolizer.
    if (COMPILER_RT_ENABLE_INTERNAL_SYMBOLIZER)
      foreach(dep clang lld llvm-tblgen opt llvm-ar llvm-link llvm-objcopy)
        if(TARGET ${dep})
          list(APPEND extra_deps ${dep})
        endif()
      endforeach()
    endif()
    if(LLVM_INCLUDE_TESTS AND TARGET llvm-dis)
      list(APPEND extra_deps llvm-dis)
    endif()
  endif()
  if("openmp" IN_LIST LLVM_ENABLE_RUNTIMES OR "offload" IN_LIST LLVM_ENABLE_RUNTIMES)
    foreach(dep opt llvm-link llvm-extract clang llvm-offload-binary clang-nvlink-wrapper)
      if(TARGET ${dep})
        list(APPEND extra_deps ${dep})
      endif()
    endforeach()
    # The offload unittests detect the GPU arch at configure time via
    # -mcpu=native.
    if(LLVM_INCLUDE_TESTS)
      if(TARGET offload-arch)
        list(APPEND extra_deps offload-arch)
      endif()
      # The offload lit tests link their programs via clang-linker-wrapper.
      if(TARGET clang-linker-wrapper)
        list(APPEND extra_deps clang-linker-wrapper)
      endif()
      # The OpenACC tests currently wrap device images using llvm-offload-wrapper.
      if(TARGET llvm-offload-wrapper)
        list(APPEND extra_deps llvm-offload-wrapper)
      endif()
    endif()
  endif()
  if("libsycl" IN_LIST LLVM_ENABLE_RUNTIMES)
    foreach(dep clang-linker-wrapper clang-sycl-linker clang llvm-offload-binary)
      if(TARGET ${dep})
        list(APPEND extra_deps ${dep})
      endif()
    endforeach()
  endif()
  set(_gpu_loader "${LLVM_TOOLS_BINARY_DIR}/llvm-gpu-loader${CMAKE_EXECUTABLE_SUFFIX}")
  foreach(name ${LLVM_RUNTIME_TARGETS})
    if(name MATCHES "^amdgpu|^amdgcn|^nvptx|^spirv")
      set(RUNTIMES_${name}_CMAKE_CROSSCOMPILING_EMULATOR "${_gpu_loader}" CACHE STRING "")
      if(TARGET llvm-offload-binary)
        list(APPEND extra_deps llvm-offload-binary)
      endif()
      if(TARGET clang-nvlink-wrapper)
        list(APPEND extra_deps clang-nvlink-wrapper)
      endif()
      if(TARGET llvm-link)
        list(APPEND extra_deps llvm-link)
      endif()
    endif()
  endforeach()
  if(LLVM_LIBC_FULL_BUILD)
    list(APPEND extra_cmake_args "-DLLVM_LIBC_FULL_BUILD=ON")
  endif()
  set(_libc_needs_in_tree_clang_tidy FALSE)
  if(TARGET clang-tidy)
    get_filename_component(_libc_in_tree_clang_tidy_real
      "${LLVM_RUNTIME_OUTPUT_INTDIR}/clang-tidy${CMAKE_EXECUTABLE_SUFFIX}"
      REALPATH)
    if(NOT LLVM_RUNTIME_TARGETS OR "default" IN_LIST LLVM_RUNTIME_TARGETS)
      if("libc" IN_LIST LLVM_ENABLE_RUNTIMES)
        if(LLVM_LIBC_ENABLE_LINTING AND NOT LLVM_LIBC_CLANG_TIDY)
          set(_libc_needs_in_tree_clang_tidy TRUE)
        elseif(LLVM_LIBC_CLANG_TIDY AND IS_ABSOLUTE "${LLVM_LIBC_CLANG_TIDY}")
          get_filename_component(_libc_clang_tidy_real
            "${LLVM_LIBC_CLANG_TIDY}" REALPATH)
          if(_libc_clang_tidy_real STREQUAL _libc_in_tree_clang_tidy_real)
            set(_libc_needs_in_tree_clang_tidy TRUE)
          endif()
        endif()
      endif()
    endif()
    foreach(target ${LLVM_RUNTIME_TARGETS})
      if(target STREQUAL "default")
        continue()
      endif()
      set(_target_runtimes "${LLVM_ENABLE_RUNTIMES}")
      if(DEFINED RUNTIMES_${target}_LLVM_ENABLE_RUNTIMES)
        set(_target_runtimes "${RUNTIMES_${target}_LLVM_ENABLE_RUNTIMES}")
      endif()
      if("libc" IN_LIST _target_runtimes)
        set(_target_libc_linting "${LLVM_LIBC_ENABLE_LINTING}")
        set(_target_libc_clang_tidy "${LLVM_LIBC_CLANG_TIDY}")
        if(DEFINED RUNTIMES_${target}_LLVM_LIBC_ENABLE_LINTING)
          set(_target_libc_linting "${RUNTIMES_${target}_LLVM_LIBC_ENABLE_LINTING}")
        endif()
        if(DEFINED RUNTIMES_${target}_LLVM_LIBC_CLANG_TIDY)
          set(_target_libc_clang_tidy "${RUNTIMES_${target}_LLVM_LIBC_CLANG_TIDY}")
        endif()
        if(_target_libc_clang_tidy)
          if(IS_ABSOLUTE "${_target_libc_clang_tidy}")
            get_filename_component(_libc_clang_tidy_real
              "${_target_libc_clang_tidy}" REALPATH)
            if(_libc_clang_tidy_real STREQUAL _libc_in_tree_clang_tidy_real)
              set(_libc_needs_in_tree_clang_tidy TRUE)
            endif()
          endif()
        elseif(_target_libc_linting)
          set(_libc_needs_in_tree_clang_tidy TRUE)
        endif()
      endif()
    endforeach()
  endif()
  if(_libc_needs_in_tree_clang_tidy)
    list(APPEND extra_deps clang-tidy)
  endif()
  if("flang" IN_LIST LLVM_ENABLE_PROJECTS)
    # Allow runtimes that can use it to access the Flang compiler
    if ("openmp" IN_LIST LLVM_ENABLE_RUNTIMES OR "flang-rt" IN_LIST LLVM_ENABLE_RUNTIMES)
      list(APPEND extra_args ENABLE_FORTRAN)
    endif()
    # Ensure REAL(16) support in runtimes to be consistent with compiler
    if(FLANG_RUNTIME_F128_MATH_LIB OR HAVE_LDBL_MANT_DIG_113)
      list(APPEND extra_cmake_args "-DFORTRAN_SUPPORTS_REAL16=1")
    else()
      list(APPEND extra_cmake_args "-DFORTRAN_SUPPORTS_REAL16=0")
    endif()
  endif()

  if(NOT LLVM_RUNTIME_TARGETS)
    runtime_default_target(
      DEPENDS ${builtins_dep} ${extra_deps}
      CMAKE_ARGS ${extra_cmake_args}
      PREFIXES ${prefixes}
      EXTRA_ARGS ${extra_args})
    set(test_targets check-runtimes)
  else()
    if("default" IN_LIST LLVM_RUNTIME_TARGETS)
      runtime_default_target(
        DEPENDS ${builtins_dep} ${extra_deps}
        CMAKE_ARGS ${extra_cmake_args}
        PREFIXES ${prefixes}
        EXTRA_ARGS ${extra_args})
      list(REMOVE_ITEM LLVM_RUNTIME_TARGETS "default")
    else()
      add_custom_target(runtimes)
      add_custom_target(runtimes-configure)
      add_custom_target(install-runtimes)
      add_custom_target(install-runtimes-stripped)
      set_target_properties(
        runtimes runtimes-configure install-runtimes install-runtimes-stripped
        PROPERTIES FOLDER "Runtimes"
      )
      if(LLVM_INCLUDE_TESTS)
        add_custom_target(check-runtimes)
        add_custom_target(runtimes-test-depends)
        set_target_properties(
          check-runtimes runtimes-test-depends
          PROPERTIES FOLDER "Runtimes"
        )
        set(test_targets "")

        # NOTE: Currently, the builtins tests are run with the runtimes build,
        # and the default runtimes target installs a check-builtins target
        # which forwards to the default builtins build. If the default runtimes
        # target is not used, we create a custom target which will depend on
        # each check-builtins-${name}.
        add_custom_target(check-builtins)
        set_target_properties(
          check-builtins
          PROPERTIES FOLDER "compiler-rt"
        )
      endif()
      if(LLVM_RUNTIME_DISTRIBUTION_COMPONENTS)
        foreach(component ${LLVM_RUNTIME_DISTRIBUTION_COMPONENTS})
          add_custom_target(${component})
          add_custom_target(install-${component})
          add_custom_target(install-${component}-stripped)
          set_target_properties(
            ${component} install-${component} install-${component}-stripped
            PROPERTIES FOLDER "${component}"
          )
        endforeach()
      endif()
    endif()

    foreach(name ${LLVM_RUNTIME_TARGETS})
      if(builtins_dep)
        if (LLVM_BUILTIN_TARGETS)
          set(builtins_dep_name "${builtins_dep}-${name}")
        else()
          set(builtins_dep_name ${builtins_dep})
        endif()
      endif()

      check_apple_target(${name} runtime)

      runtime_register_target(${name}
        DEPENDS ${builtins_dep_name} ${extra_deps}
        CMAKE_ARGS -DLLVM_DEFAULT_TARGET_TRIPLE=${name} ${extra_cmake_args}
        EXTRA_ARGS TARGET_TRIPLE ${name} ${extra_args})
    endforeach()

    foreach(multilib ${LLVM_RUNTIME_MULTILIBS})
      foreach(name ${LLVM_RUNTIME_MULTILIB_${multilib}_TARGETS})
        runtime_register_target(${name}+${multilib}
          DEPENDS ${${name}_runtime_targets}
          CMAKE_ARGS -DLLVM_DEFAULT_TARGET_TRIPLE=${name}
                     -DLLVM_RUNTIMES_LIBDIR_SUBDIR=${multilib}
                     ${extra_cmake_args}
          BASE_NAME ${name}
          EXTRA_ARGS TARGET_TRIPLE ${name} ${extra_args})
      endforeach()
    endforeach()

    # Generate a default multilib.yaml for each runtime target that has one.
    if(LLVM_RUNTIME_MULTILIBS)
      set(_multilib_yaml_outputs)
      foreach(name ${LLVM_RUNTIME_TARGETS})
        set(_multilibs_for_target)
        foreach(multilib ${LLVM_RUNTIME_MULTILIBS})
          if("${name}" IN_LIST LLVM_RUNTIME_MULTILIB_${multilib}_TARGETS)
            list(APPEND _multilibs_for_target "${multilib}")
          endif()
        endforeach()

        # Generate the file into a temporary. We only copy this if the user has
        # not provided one either in the build tree or the install directory.
        if(_multilibs_for_target)
          set(_yaml [=[
MultilibVersion: 1.0

Variants:
- Dir: .
  Flags: []
]=])
          set(_flag_values "")
          foreach(multilib ${_multilibs_for_target})
            string(APPEND _yaml "\
- Dir: ${multilib}
  Flags: [-fmultilib-flag=${multilib}]
")
            string(APPEND _flag_values "\
  - Name: ${multilib}
")
          endforeach()
          string(APPEND _yaml "
Mappings: []

Flags:
- Name: multilib
  Values:
  - Name: none
${_flag_values}\
  Default: none
")

          set(_staged_dir "${CMAKE_CURRENT_BINARY_DIR}/multilib-yaml/${name}")
          set(_staged "${_staged_dir}/multilib.yaml")
          set(_dest "${LLVM_LIBRARY_DIR}/${name}/multilib.yaml")
          file(GENERATE OUTPUT "${_staged}" CONTENT "${_yaml}")

          # Omitting DEPENDS so the command only runs when OUTPUT is absent.
          add_custom_command(
            OUTPUT "${_dest}"
            COMMAND "${CMAKE_COMMAND}" -E copy "${_staged}" "${_dest}"
            COMMENT "Generating default multilib.yaml for ${name}")
          list(APPEND _multilib_yaml_outputs "${_dest}")

          install(CODE "
            set(_inst \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/${name}/multilib.yaml\")
            if(NOT EXISTS \"\${_inst}\")
              file(INSTALL \"${_staged}\"
                   DESTINATION \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/${name}\")
            endif()
          ")
        endif()
      endforeach()

      if(_multilib_yaml_outputs)
        add_custom_target(runtimes-multilib-yaml ALL DEPENDS ${_multilib_yaml_outputs})
        set_target_properties(runtimes-multilib-yaml PROPERTIES FOLDER "Runtimes")
      endif()
    endif()
  endif()

  if(NOT LLVM_BUILD_INSTRUMENTED AND CLANG_ENABLE_BOOTSTRAP)
    # TODO: This is a hack needed because the libcxx headers are copied into the
    # build directory during configuration. Without that step the clang in the
    # build directory cannot find the C++ headers in certain configurations.
    # I need to build a mechanism for runtime projects to provide CMake code
    # that executes at LLVM configuration time to handle this case.
    add_dependencies(clang-bootstrap-deps runtimes-configure)
    # We need to add the runtimes as a dependency because compiler-rt can be
    # built as part of runtimes and we need the profile runtime for PGO
    add_dependencies(clang-bootstrap-deps runtimes)
  endif()

  if(LLVM_INCLUDE_TESTS)
    set_property(GLOBAL APPEND PROPERTY LLVM_ALL_ADDITIONAL_TEST_DEPENDS runtimes-test-depends)

    # Flang is not in extra_deps to avoid making runtimes configure depend on
    # it being fully built, but tests still need it.
    set(extra_test_deps ${extra_deps})
    if(TARGET flang)
      list(APPEND extra_test_deps flang)
    endif()

    foreach(target ${test_targets} ${SUB_CHECK_TARGETS})
      add_dependencies(${target} ${extra_test_deps})
    endforeach()

    # The offload tests compile programs for the GPU targets, which link
    # against the device runtimes (e.g. libompdevice, libc) built for them.
    if(TARGET check-offload)
      foreach(name ${LLVM_RUNTIME_TARGETS})
        if(name MATCHES "^amdgpu|^amdgcn|^nvptx|^spirv" AND
           TARGET runtimes-${name})
          add_dependencies(check-offload runtimes-${name})
        endif()
      endforeach()
    endif()

    set_property(GLOBAL APPEND PROPERTY LLVM_ALL_ADDITIONAL_TEST_TARGETS runtimes ${extra_test_deps})
  endif()

  # Flang tests depend on module files built by the runtimes.
  if (TARGET flang-rt-test-deps)
    if (TARGET flang-rt-mod)
      add_dependencies(flang-rt-test-deps flang-rt-mod)
    endif ()
    if (TARGET libomp-mod)
      add_dependencies(flang-rt-test-deps libomp-mod)
    endif ()
  endif ()
endif()

if(LIBOMP_ENABLE_ARM64X)
  # TODO: This only needs to depend on openmp-arm64ec-pc-windows-msvc, but the
  # openmp targets set up for cross build runtimes don't currently work correctly.
  add_dependencies(runtimes-configure runtimes-arm64ec-pc-windows-msvc-build)
endif()
