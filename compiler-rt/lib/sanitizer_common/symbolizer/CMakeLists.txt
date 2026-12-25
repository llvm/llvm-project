include(ExternalProject)

# The nested builds are always Release, so use a single-config generator.
get_property(SYMBOLIZER_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(SYMBOLIZER_MULTI_CONFIG)
  set(SYMBOLIZER_GENERATOR Ninja)
  set(SYMBOLIZER_LIBCXX_GENERATOR GENERATOR Ninja)
else()
  set(SYMBOLIZER_GENERATOR "${CMAKE_GENERATOR}")
  set(SYMBOLIZER_LIBCXX_GENERATOR)
endif()

set(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC "$ENV{ZLIB_SRC}" CACHE PATH
    "Path to a local copy of zlib source for the internal symbolizer. If empty, \
zlib is downloaded. The default is $ZLIB_SRC from the first configure.")
mark_as_advanced(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC)

# The tools run on the host.
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_HOST_WIN32)
    set(SYMBOLIZER_EXE_SUFFIX ".exe")
  else()
    set(SYMBOLIZER_EXE_SUFFIX "")
  endif()
else()
  set(SYMBOLIZER_EXE_SUFFIX "${CMAKE_EXECUTABLE_SUFFIX}")
endif()
set(SYMBOLIZER_CC "${LLVM_TOOLS_BINARY_DIR}/clang${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_CXX "${LLVM_TOOLS_BINARY_DIR}/clang++${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_TBLGEN "${LLVM_TOOLS_BINARY_DIR}/llvm-tblgen${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_OPT "${LLVM_TOOLS_BINARY_DIR}/opt${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_AR "${LLVM_TOOLS_BINARY_DIR}/llvm-ar${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_RANLIB "${LLVM_TOOLS_BINARY_DIR}/llvm-ranlib${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_LINK "${LLVM_TOOLS_BINARY_DIR}/llvm-link${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_OBJCOPY "${LLVM_TOOLS_BINARY_DIR}/llvm-objcopy${SYMBOLIZER_EXE_SUFFIX}")
set(SYMBOLIZER_NM "${LLVM_TOOLS_BINARY_DIR}/llvm-nm${SYMBOLIZER_EXE_SUFFIX}")

# Keep the GNU Make jobserver for the nested builds.
if(CMAKE_GENERATOR MATCHES "Make")
  set(SYMBOLIZER_BUILD_TARGETS "$(MAKE)")
else()
  set(SYMBOLIZER_BUILD_TARGETS ${CMAKE_COMMAND} --build <BINARY_DIR> --target)
endif()

set(SYMBOLIZER_PASSTHROUGH_VARS CMAKE_C_COMPILER_LAUNCHER
                                CMAKE_CXX_COMPILER_LAUNCHER
                                CMAKE_SYSROOT)
if(CMAKE_GENERATOR MATCHES "Ninja" OR NOT SYMBOLIZER_MULTI_CONFIG)
  # Otherwise it is not the tool for SYMBOLIZER_GENERATOR.
  list(APPEND SYMBOLIZER_PASSTHROUGH_VARS CMAKE_MAKE_PROGRAM)
endif()
set(SYMBOLIZER_PASSTHROUGH_ARGS "")
foreach(var IN LISTS SYMBOLIZER_PASSTHROUGH_VARS)
  if(DEFINED ${var} AND NOT "${${var}}" STREQUAL "")
    # Launchers can be lists, see LIST_SEPARATOR below.
    string(REPLACE ";" "|" value "${${var}}")
    list(APPEND SYMBOLIZER_PASSTHROUGH_ARGS "-D${var}=${value}")
  endif()
endforeach()

set(SYMBOLIZER_PYTHON_ARGS "")
if(DEFINED Python3_EXECUTABLE AND NOT "${Python3_EXECUTABLE}" STREQUAL "")
  list(APPEND SYMBOLIZER_PYTHON_ARGS "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}")
endif()

get_filename_component(SYMBOLIZER_LLVM_SRC "${LLVM_MAIN_SRC_DIR}" REALPATH)

# add_custom_libcxx requires these, but they can be unset if libc++ is not
# enabled in the main build.
if(NOT COMPILER_RT_LIBCXX_PATH)
  set(COMPILER_RT_LIBCXX_PATH "${SYMBOLIZER_LLVM_SRC}/../libcxx")
endif()
if(NOT COMPILER_RT_LIBCXXABI_PATH)
  set(COMPILER_RT_LIBCXXABI_PATH "${SYMBOLIZER_LLVM_SRC}/../libcxxabi")
endif()

if(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC)
  get_filename_component(SYMBOLIZER_ZLIB_SRC
                         "${COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC}" REALPATH)
  # zlib is copied again if these change.
  file(GLOB SYMBOLIZER_ZLIB_SRC_FILES CONFIGURE_DEPENDS
       "${SYMBOLIZER_ZLIB_SRC}/*.[ch]" "${SYMBOLIZER_ZLIB_SRC}/CMakeLists.txt")
  set(SYMBOLIZER_ZLIB_SRC_DEP "")
else()
  set(SYMBOLIZER_ZLIB_SRC "${CMAKE_CURRENT_BINARY_DIR}/zlib-src")
  set(SYMBOLIZER_ZLIB_SRC_FILES)
  set(SYMBOLIZER_ZLIB_SRC_DEP "RTSanitizerCommonSymbolizerInternalZlibSrc")
  ExternalProject_Add(${SYMBOLIZER_ZLIB_SRC_DEP}
    PREFIX "${CMAKE_CURRENT_BINARY_DIR}/zlib-download"
    SOURCE_DIR "${SYMBOLIZER_ZLIB_SRC}"
    GIT_REPOSITORY https://github.com/madler/zlib.git
    GIT_TAG master
    GIT_SHALLOW TRUE
    UPDATE_COMMAND ""
    PATCH_COMMAND ""
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
    EXCLUDE_FROM_ALL TRUE
  )
endif()

# Rebuild if the tools change. In other builds the tools may not exist yet, and
# there may be no rules to build them.
set(SYMBOLIZER_COMPILE_TOOLS)
set(SYMBOLIZER_LINK_TOOLS)
set(SYMBOLIZER_OPT_TOOLS)
set(SYMBOLIZER_CODEGEN_TOOLS)
if(LLVM_RUNTIMES_BUILD OR COMPILER_RT_STANDALONE_BUILD)
  set(SYMBOLIZER_COMPILE_TOOLS "${SYMBOLIZER_CXX}")
  set(SYMBOLIZER_LINK_TOOLS "${SYMBOLIZER_LINK}")
  set(SYMBOLIZER_OPT_TOOLS "${SYMBOLIZER_OPT}")
  set(SYMBOLIZER_CODEGEN_TOOLS "${SYMBOLIZER_CC}" "${SYMBOLIZER_OBJCOPY}" "${SYMBOLIZER_NM}")
endif()

set(SYMBOLIZER_LLVM_LIBS
  LLVMSymbolize
  LLVMObject
  LLVMBinaryFormat
  LLVMDebugInfoDWARF
  LLVMDebugInfoDWARFLowLevel
  LLVMDebugInfoGSYM
  LLVMSupport
  LLVMDebugInfoPDB
  LLVMDebugInfoMSF
  LLVMDebugInfoCodeView
  LLVMDebuginfod
  LLVMDemangle
  LLVMMC
  LLVMTextAPI
  LLVMTargetParser
  LLVMCore
  LLVMOption
)

set(SYMBOLIZER_API
  __sanitizer_symbolize_code
  __sanitizer_symbolize_data
  __sanitizer_symbolize_frame
  __sanitizer_symbolize_flush
  __sanitizer_symbolize_demangle
  __sanitizer_symbolize_set_demangle
  __sanitizer_symbolize_set_inline_frames
)
string(JOIN "," SYMBOLIZER_API_CSV ${SYMBOLIZER_API})
string(JOIN "\n" SYMBOLIZER_API_LINES ${SYMBOLIZER_API})
set(SYMBOLIZER_API_FILE "${CMAKE_CURRENT_BINARY_DIR}/api_list.txt")
file(CONFIGURE OUTPUT "${SYMBOLIZER_API_FILE}"
     CONTENT "${SYMBOLIZER_API_LINES}\n")

foreach(arch ${SANITIZER_COMMON_SUPPORTED_ARCH})
  get_target_flags_for_arch(${arch} TARGET_CFLAGS)
  get_compiler_rt_target(${arch} TARGET_TRIPLE)

  # Flags that select the target. They go to CMAKE_<LANG>_FLAGS of the nested
  # builds, because configure checks do not use CMAKE_<LANG>_FLAGS_RELEASE.
  set(TARGET_FLAGS ${TARGET_CFLAGS})
  # -m32 is not set if i386 is the default target.
  if("-m32" IN_LIST TARGET_CFLAGS OR arch STREQUAL "i386")
    # Avoid new wrappers.
    list(APPEND TARGET_FLAGS -U_FILE_OFFSET_BITS)
  endif()
  list(APPEND TARGET_FLAGS -target ${TARGET_TRIPLE})
  string(JOIN " " TARGET_FLAGS_STR ${TARGET_FLAGS})

  set(BASE_FLAGS
    -fPIC
    -flto
    -Oz
    -g0
    -DNDEBUG
    -Wno-unused-command-line-argument
    -include "${CMAKE_CURRENT_SOURCE_DIR}/../sanitizer_redefine_builtins.h"
    -DSANITIZER_COMMON_REDEFINE_BUILTINS_IN_STD
    -Wno-language-extension-token
  )
  string(JOIN " " BASE_FLAGS_STR ${BASE_FLAGS})
  set(LINK_FLAGS "-fuse-ld=lld -target ${TARGET_TRIPLE}")

  set(WORK_DIR
      "${CMAKE_CURRENT_BINARY_DIR}/RTSanitizerCommonSymbolizerInternal.${arch}")
  set(ZLIB_DIR "${WORK_DIR}/zlib")
  set(ZLIB_INSTALL "${WORK_DIR}/zlib-install")
  set(ZLIB_LIB "${ZLIB_INSTALL}/lib/libz.a")
  set(LIBCXX_INSTALL "${WORK_DIR}/libcxx")
  set(LIBCXX_LIB "${LIBCXX_INSTALL}/lib/libc++.a")
  set(LIBCXXABI_LIB "${LIBCXX_INSTALL}/lib/libc++abi.a")
  set(LLVM_DIR "${WORK_DIR}/llvm")
  set(LLVM_BUILD "${LLVM_DIR}/build")
  set(SYMBOLIZER_BUILD "${WORK_DIR}/symbolizer")

  set(ZLIB_TARGET "RTSanitizerCommonSymbolizerInternalZlib.${arch}")
  ExternalProject_Add(${ZLIB_TARGET}
    PREFIX "${ZLIB_DIR}"
    SOURCE_DIR "${ZLIB_DIR}/source"
    BINARY_DIR "${ZLIB_DIR}/build"
    INSTALL_DIR "${ZLIB_INSTALL}"
    # Build a copy, because zlib before 1.3.2 modifies the source directory.
    DOWNLOAD_COMMAND ${CMAKE_COMMAND} -E rm -rf <SOURCE_DIR>
             COMMAND ${CMAKE_COMMAND} -E copy_directory
                     "${SYMBOLIZER_ZLIB_SRC}" <SOURCE_DIR>
    UPDATE_COMMAND ""
    CMAKE_GENERATOR "${SYMBOLIZER_GENERATOR}"
    CMAKE_ARGS ${SYMBOLIZER_PASSTHROUGH_ARGS}
               -DCMAKE_BUILD_TYPE=Release
               -DCMAKE_C_COMPILER=${SYMBOLIZER_CC}
               -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_AR=${SYMBOLIZER_AR}
               -DCMAKE_RANLIB=${SYMBOLIZER_RANLIB}
               "-DCMAKE_C_FLAGS=${TARGET_FLAGS_STR}"
               "-DCMAKE_C_FLAGS_RELEASE=${BASE_FLAGS_STR} -Wno-deprecated-non-prototype"
               "-DCMAKE_EXE_LINKER_FLAGS=${LINK_FLAGS}"
    # Do not use the install target, it needs the shared library before 1.3.2.
    BUILD_COMMAND ${SYMBOLIZER_BUILD_TARGETS} zlibstatic
    INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory
                    <INSTALL_DIR>/include <INSTALL_DIR>/lib
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    <SOURCE_DIR>/zlib.h <BINARY_DIR>/zconf.h <INSTALL_DIR>/include
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    <BINARY_DIR>/libz.a "${ZLIB_LIB}"
    INSTALL_BYPRODUCTS "${ZLIB_LIB}"
    BUILD_ALWAYS TRUE
    DEPENDS ${SYMBOLIZER_ZLIB_SRC_DEP}
    LIST_SEPARATOR |
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    USES_TERMINAL_INSTALL TRUE
    EXCLUDE_FROM_ALL TRUE
  )
  ExternalProject_Add_StepDependencies(${ZLIB_TARGET} download
                                       ${SYMBOLIZER_ZLIB_SRC_FILES})

  set(LIBCXX_FLAGS_STR "${BASE_FLAGS_STR} -Wno-macro-redefined")
  set(LIBCXX_TARGET "RTSanitizerCommonSymbolizerInternalLibcxx.${arch}")
  add_custom_libcxx(${LIBCXX_TARGET} "${LIBCXX_INSTALL}"
    ${SYMBOLIZER_LIBCXX_GENERATOR}
    # Override the flags, the target and the toolchain of the main build.
    CMAKE_ARGS ${SYMBOLIZER_PASSTHROUGH_ARGS}
               ${SYMBOLIZER_PYTHON_ARGS}
               -DCMAKE_TOOLCHAIN_FILE=
               -DCMAKE_C_COMPILER_TARGET=${TARGET_TRIPLE}
               -DCMAKE_CXX_COMPILER_TARGET=${TARGET_TRIPLE}
               "-DCMAKE_C_FLAGS=${TARGET_FLAGS_STR}"
               "-DCMAKE_CXX_FLAGS=${TARGET_FLAGS_STR}"
               -DCMAKE_C_COMPILER=${SYMBOLIZER_CC}
               -DCMAKE_CXX_COMPILER=${SYMBOLIZER_CXX}
               -DCMAKE_AR=${SYMBOLIZER_AR}
               -DCMAKE_RANLIB=${SYMBOLIZER_RANLIB}
               -DLIBCXX_ABI_NAMESPACE=__InternalSymbolizer
               -DLIBCXX_EXTRA_SITE_DEFINES=_LIBCPP_DISABLE_VISIBILITY_ANNOTATIONS|_LIBCXXABI_DISABLE_VISIBILITY_ANNOTATIONS
               "-DCMAKE_C_FLAGS_RELEASE=${LIBCXX_FLAGS_STR}"
               "-DCMAKE_CXX_FLAGS_RELEASE=${LIBCXX_FLAGS_STR}"
               -DLIBCXXABI_ENABLE_ASSERTIONS=OFF
               -DLIBCXXABI_ENABLE_EXCEPTIONS=OFF
               -DLIBCXX_ENABLE_EXCEPTIONS=OFF
               -DLIBCXX_ENABLE_RTTI=OFF
               # The symbols are internalized later.
               -DLIBCXXABI_HERMETIC_STATIC_LIBRARY=OFF
               -DLIBCXX_HERMETIC_STATIC_LIBRARY=OFF
               -DLIBCXX_ENABLE_STATIC_ABI_LIBRARY=OFF
  )

  set(CODEGEN_FLAGS ${TARGET_FLAGS} ${BASE_FLAGS} -fno-rtti -fno-exceptions)
  set(LLVM_CFLAGS_STR "${BASE_FLAGS_STR} -fno-rtti -fno-exceptions -Wno-global-constructors")
  # Configure checks need libc++ headers as well.
  set(LLVM_TARGET_CXXFLAGS_STR
      "-isystem ${LIBCXX_INSTALL}/include -isystem ${LIBCXX_INSTALL}/include/c++/v1 ${TARGET_FLAGS_STR} -nostdinc++ -Wno-unused-command-line-argument")
  set(LLVM_CXXFLAGS_STR "${LLVM_CFLAGS_STR} -I${ZLIB_INSTALL}/include")

  set(LLVM_ARCHIVES "")
  foreach(lib IN LISTS SYMBOLIZER_LLVM_LIBS)
    list(APPEND LLVM_ARCHIVES
         "${LLVM_BUILD}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}${lib}${CMAKE_STATIC_LIBRARY_SUFFIX}")
  endforeach()

  set(LLVM_TARGET "RTSanitizerCommonSymbolizerInternalLLVM.${arch}")
  ExternalProject_Add(${LLVM_TARGET}
    PREFIX "${LLVM_DIR}"
    SOURCE_DIR "${SYMBOLIZER_LLVM_SRC}"
    BINARY_DIR "${LLVM_BUILD}"
    CMAKE_GENERATOR "${SYMBOLIZER_GENERATOR}"
    CMAKE_ARGS ${SYMBOLIZER_PASSTHROUGH_ARGS}
               ${SYMBOLIZER_PYTHON_ARGS}
               -DCMAKE_BUILD_TYPE=Release
               -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_CXX_COMPILER_WORKS=ON
               -DCMAKE_C_COMPILER=${SYMBOLIZER_CC}
               -DCMAKE_CXX_COMPILER=${SYMBOLIZER_CXX}
               -DCMAKE_AR=${SYMBOLIZER_AR}
               -DCMAKE_RANLIB=${SYMBOLIZER_RANLIB}
               -DLLVM_ENABLE_LIBCXX=ON
               "-DCMAKE_C_FLAGS=${TARGET_FLAGS_STR}"
               "-DCMAKE_CXX_FLAGS=${LLVM_TARGET_CXXFLAGS_STR}"
               "-DCMAKE_C_FLAGS_RELEASE=${LLVM_CFLAGS_STR}"
               "-DCMAKE_CXX_FLAGS_RELEASE=${LLVM_CXXFLAGS_STR}"
               "-DCMAKE_EXE_LINKER_FLAGS=${LINK_FLAGS} -stdlib=libc++ -L${LIBCXX_INSTALL}/lib"
               -DLLVM_TABLEGEN=${SYMBOLIZER_TBLGEN}
               -DLLVM_INCLUDE_TESTS=OFF
               -DLLVM_ENABLE_ZLIB=FORCE_ON
               -DHAVE_ZLIB=1
               "-DZLIB_INCLUDE_DIR=${ZLIB_INSTALL}/include"
               "-DZLIB_LIBRARY=${ZLIB_LIB}"
               -DLLVM_ENABLE_ZSTD=OFF
               -DLLVM_ENABLE_THREADS=OFF
    BUILD_COMMAND ${SYMBOLIZER_BUILD_TARGETS} ${SYMBOLIZER_LLVM_LIBS}
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS ${LLVM_ARCHIVES}
    BUILD_ALWAYS TRUE
    # Do not reconfigure after each build of the dependencies.
    CONFIGURE_HANDLED_BY_BUILD TRUE
    LIST_SEPARATOR |
    DEPENDS ${LIBCXX_TARGET} ${ZLIB_TARGET}
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    EXCLUDE_FROM_ALL TRUE
  )

  # The nested builds do not track the compiler, and precompiled headers from
  # another compiler are errors.
  if(SYMBOLIZER_COMPILE_TOOLS)
    foreach(target IN ITEMS ${ZLIB_TARGET} ${LIBCXX_TARGET} ${LLVM_TARGET})
      ExternalProject_Add_Step(${target} clean-old-compiler
        COMMAND ${SYMBOLIZER_BUILD_TARGETS} clean
        WORKING_DIRECTORY <BINARY_DIR>
        DEPENDS ${SYMBOLIZER_COMPILE_TOOLS}
        DEPENDEES configure
        DEPENDERS build
      )
    endforeach()
  endif()

  set(SYMBOLIZER_CXX_FLAGS
    -isystem "${LIBCXX_INSTALL}/include"
    -isystem "${LIBCXX_INSTALL}/include/c++/v1"
    ${CODEGEN_FLAGS}
    -Wno-global-constructors
    -nostdinc++
    "-I${ZLIB_INSTALL}/include"
    "-I${SYMBOLIZER_LLVM_SRC}/include"
    "-I${LLVM_BUILD}/include"
    -std=c++17
  )
  if(CMAKE_SYSROOT)
    list(APPEND SYMBOLIZER_CXX_FLAGS "--sysroot=${CMAKE_SYSROOT}")
  endif()
  set(SYMBOLIZER_OBJS "")
  foreach(src IN ITEMS sanitizer_symbolize.cpp sanitizer_wrappers.cpp)
    set(obj "${SYMBOLIZER_BUILD}/${src}.o")
    add_custom_command(
      OUTPUT "${obj}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${SYMBOLIZER_BUILD}"
      COMMAND "${SYMBOLIZER_CXX}" ${SYMBOLIZER_CXX_FLAGS}
              -c "${CMAKE_CURRENT_SOURCE_DIR}/${src}" -o "${obj}"
              -MD -MF "${obj}.d"
      DEPFILE "${obj}.d"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${src}"
              ${LIBCXX_TARGET}
              ${ZLIB_TARGET}
              ${LLVM_TARGET}
              ${SYMBOLIZER_COMPILE_TOOLS}
      COMMENT "Compiling internal symbolizer ${src} (${arch})"
      VERBATIM
    )
    list(APPEND SYMBOLIZER_OBJS "${obj}")
  endforeach()

  set(ALL_BC "${SYMBOLIZER_BUILD}/all.bc")
  add_custom_command(
    OUTPUT "${ALL_BC}"
    COMMAND "${SYMBOLIZER_LINK}"
            "${LIBCXX_LIB}"
            "${LIBCXXABI_LIB}"
            ${LLVM_ARCHIVES}
            "${ZLIB_LIB}"
            ${SYMBOLIZER_OBJS}
            -ignore-non-bitcode
            -o "${ALL_BC}"
    DEPENDS ${SYMBOLIZER_OBJS}
            ${SYMBOLIZER_LINK_TOOLS}
            "${LIBCXX_LIB}"
            "${LIBCXXABI_LIB}"
            ${LLVM_ARCHIVES}
            "${ZLIB_LIB}"
    COMMENT "Linking internal symbolizer bitcode (${arch})"
    VERBATIM
  )

  set(OPT_BC "${SYMBOLIZER_BUILD}/opt.bc")
  add_custom_command(
    OUTPUT "${OPT_BC}"
    COMMAND "${SYMBOLIZER_OPT}"
            -passes=internalize
            "-internalize-public-api-list=${SYMBOLIZER_API_CSV}"
            "${ALL_BC}"
            -o "${OPT_BC}"
    DEPENDS "${ALL_BC}" ${SYMBOLIZER_OPT_TOOLS}
    COMMENT "Internalizing internal symbolizer symbols (${arch})"
    VERBATIM
  )

  set(SYMBOLIZER_OBJ "${SYMBOLIZER_BUILD}/symbolizer.o")
  set(OUTPUT_OBJ "${CMAKE_CURRENT_BINARY_DIR}/RTSanitizerCommonSymbolizerInternal.${arch}.o")
  add_custom_command(
    OUTPUT "${OUTPUT_OBJ}"
    COMMAND "${SYMBOLIZER_CC}" ${CODEGEN_FLAGS} -fno-lto
            -c "${OPT_BC}" -o "${SYMBOLIZER_OBJ}"
    COMMAND "${SYMBOLIZER_OBJCOPY}"
            "--keep-global-symbols=${SYMBOLIZER_API_FILE}"
            "${SYMBOLIZER_OBJ}"
    COMMAND "${CMAKE_COMMAND}"
            "-DNM=${SYMBOLIZER_NM}"
            "-DINPUT=${SYMBOLIZER_OBJ}"
            "-DEXPECTED=${CMAKE_CURRENT_SOURCE_DIR}/scripts/global_symbols.txt"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_global_symbols.cmake"
    COMMAND "${CMAKE_COMMAND}" -E copy "${SYMBOLIZER_OBJ}" "${OUTPUT_OBJ}"
    DEPENDS "${OPT_BC}"
            ${SYMBOLIZER_CODEGEN_TOOLS}
            "${SYMBOLIZER_API_FILE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/global_symbols.txt"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_global_symbols.cmake"
    COMMENT "Building and verifying internal symbolizer object (${arch})"
    VERBATIM
  )

  add_custom_target(RTSanitizerCommonSymbolizerInternalObj.${arch}
                    DEPENDS "${OUTPUT_OBJ}")

  add_dependencies(RTSanitizerCommonSymbolizerInternal.${arch}
                   RTSanitizerCommonSymbolizerInternalObj.${arch})

  set_property(TARGET RTSanitizerCommonSymbolizerInternal.${arch}
               PROPERTY IMPORTED_OBJECTS "${OUTPUT_OBJ}")
endforeach()
