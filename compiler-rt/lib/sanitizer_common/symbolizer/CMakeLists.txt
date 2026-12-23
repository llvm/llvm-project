include(ExternalProject)

set(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC "$ENV{ZLIB_SRC}" CACHE PATH
    "Path to a local copy of zlib source for the internal symbolizer")
mark_as_advanced(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC)

set(SYMBOLIZER_CC "${LLVM_TOOLS_BINARY_DIR}/clang${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_CXX "${LLVM_TOOLS_BINARY_DIR}/clang++${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_TBLGEN "${LLVM_TOOLS_BINARY_DIR}/llvm-tblgen${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_OPT "${LLVM_TOOLS_BINARY_DIR}/opt${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_AR "${LLVM_TOOLS_BINARY_DIR}/llvm-ar${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_RANLIB "${LLVM_TOOLS_BINARY_DIR}/llvm-ranlib${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_LINK "${LLVM_TOOLS_BINARY_DIR}/llvm-link${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_OBJCOPY "${LLVM_TOOLS_BINARY_DIR}/llvm-objcopy${CMAKE_EXECUTABLE_SUFFIX}")
set(SYMBOLIZER_NM "${LLVM_TOOLS_BINARY_DIR}/llvm-nm${CMAKE_EXECUTABLE_SUFFIX}")

set(SYMBOLIZER_TOOL_DEPS "")
foreach(tool IN ITEMS clang lld llvm-tblgen opt llvm-ar llvm-ranlib llvm-link
                      llvm-objcopy llvm-nm)
  if(TARGET ${tool})
    list(APPEND SYMBOLIZER_TOOL_DEPS ${tool})
  endif()
endforeach()

set(SYMBOLIZER_PASSTHROUGH_ARGS "")
foreach(var IN ITEMS CMAKE_C_COMPILER_LAUNCHER
                     CMAKE_CXX_COMPILER_LAUNCHER
                     CMAKE_SYSROOT
                     CMAKE_MAKE_PROGRAM)
  if(DEFINED ${var} AND NOT "${${var}}" STREQUAL "")
    list(APPEND SYMBOLIZER_PASSTHROUGH_ARGS "-D${var}=${${var}}")
  endif()
endforeach()

set(SYMBOLIZER_PYTHON_ARGS "")
if(DEFINED Python3_EXECUTABLE AND NOT "${Python3_EXECUTABLE}" STREQUAL "")
  list(APPEND SYMBOLIZER_PYTHON_ARGS "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}")
endif()

get_filename_component(SYMBOLIZER_LLVM_SRC "${LLVM_MAIN_SRC_DIR}" REALPATH)
get_filename_component(SYMBOLIZER_RUNTIMES_SRC "${SYMBOLIZER_LLVM_SRC}/../runtimes" REALPATH)

if(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC)
  get_filename_component(SYMBOLIZER_ZLIB_SRC
                         "${COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC}" REALPATH)
  set(SYMBOLIZER_ZLIB_SRC_DEP "")
else()
  set(SYMBOLIZER_ZLIB_SRC "${CMAKE_CURRENT_BINARY_DIR}/zlib-src")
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

  if(EXISTS "${SYMBOLIZER_CC}")
    set(TRIPLE_CC "${SYMBOLIZER_CC}")
  else()
    set(TRIPLE_CC "${CMAKE_C_COMPILER}")
  endif()
  execute_process(
    COMMAND "${TRIPLE_CC}" -print-target-triple ${TARGET_CFLAGS}
    OUTPUT_VARIABLE TARGET_TRIPLE
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TRIPLE_RESULT
  )
  if(NOT TRIPLE_RESULT EQUAL 0)
    message(FATAL_ERROR
            "Failed to determine target triple for ${arch} using ${TRIPLE_CC}")
  endif()

  set(BASE_FLAGS ${TARGET_CFLAGS})
  if("-m32" IN_LIST TARGET_CFLAGS)
    # Avoid new wrappers.
    list(APPEND BASE_FLAGS -U_FILE_OFFSET_BITS)
  endif()
  list(APPEND BASE_FLAGS
    -fPIC
    -flto
    -Oz
    -g0
    -DNDEBUG
    -target ${TARGET_TRIPLE}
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
  set(ZLIB_LIB "${ZLIB_INSTALL}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}z${CMAKE_STATIC_LIBRARY_SUFFIX}")
  set(LIBCXX_DIR "${WORK_DIR}/libcxx")
  set(LIBCXX_INSTALL "${WORK_DIR}/libcxx-install")
  set(LIBCXX_LIB "${LIBCXX_INSTALL}/lib/libc++.a")
  set(LIBCXXABI_LIB "${LIBCXX_INSTALL}/lib/libc++abi.a")
  set(LLVM_DIR "${WORK_DIR}/llvm")
  set(LLVM_BUILD "${LLVM_DIR}/build")
  set(SYMBOLIZER_BUILD "${WORK_DIR}/symbolizer")

  set(ZLIB_TARGET "RTSanitizerCommonSymbolizerInternalZlib.${arch}")
  ExternalProject_Add(${ZLIB_TARGET}
    PREFIX "${ZLIB_DIR}"
    SOURCE_DIR "${SYMBOLIZER_ZLIB_SRC}"
    BINARY_DIR "${ZLIB_DIR}/build"
    INSTALL_DIR "${ZLIB_INSTALL}"
    DOWNLOAD_COMMAND ""
    UPDATE_COMMAND ""
    CMAKE_ARGS ${SYMBOLIZER_PASSTHROUGH_ARGS}
               -DCMAKE_BUILD_TYPE=Release
               -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
               -DCMAKE_INSTALL_LIBDIR=lib
               -DCMAKE_INSTALL_MESSAGE=NEVER
               -DCMAKE_C_COMPILER=${SYMBOLIZER_CC}
               -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_AR=${SYMBOLIZER_AR}
               -DCMAKE_RANLIB=${SYMBOLIZER_RANLIB}
               "-DCMAKE_C_FLAGS_RELEASE=${BASE_FLAGS_STR} -Wno-deprecated-non-prototype"
               "-DCMAKE_EXE_LINKER_FLAGS=${LINK_FLAGS}"
               -DZLIB_BUILD_TESTING=OFF
               -DZLIB_BUILD_SHARED=OFF
               -DZLIB_BUILD_STATIC=ON
               -DZLIB_INSTALL=ON
    INSTALL_BYPRODUCTS "${ZLIB_LIB}"
    DEPENDS ${SYMBOLIZER_ZLIB_SRC_DEP} ${SYMBOLIZER_TOOL_DEPS}
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    USES_TERMINAL_INSTALL TRUE
    EXCLUDE_FROM_ALL TRUE
  )

  set(LIBCXX_FLAGS_STR "${BASE_FLAGS_STR} -Wno-macro-redefined")
  set(LIBCXX_TARGET "RTSanitizerCommonSymbolizerInternalLibcxx.${arch}")
  ExternalProject_Add(${LIBCXX_TARGET}
    PREFIX "${LIBCXX_DIR}"
    SOURCE_DIR "${SYMBOLIZER_RUNTIMES_SRC}"
    BINARY_DIR "${LIBCXX_DIR}/build"
    INSTALL_DIR "${LIBCXX_INSTALL}"
    CMAKE_ARGS ${SYMBOLIZER_PASSTHROUGH_ARGS}
               ${SYMBOLIZER_PYTHON_ARGS}
               -DCMAKE_BUILD_TYPE=Release
               -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
               -DCMAKE_INSTALL_LIBDIR=lib
               -DCMAKE_INSTALL_MESSAGE=NEVER
               -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_CXX_COMPILER_WORKS=ON
               -DCMAKE_C_COMPILER=${SYMBOLIZER_CC}
               -DCMAKE_CXX_COMPILER=${SYMBOLIZER_CXX}
               -DCMAKE_AR=${SYMBOLIZER_AR}
               -DCMAKE_RANLIB=${SYMBOLIZER_RANLIB}
               -DLLVM_ENABLE_RUNTIMES=libcxx|libcxxabi
               -DLLVM_ENABLE_PER_TARGET_RUNTIME_DIR=OFF
               -DLLVM_INCLUDE_TESTS=OFF
               -DLLVM_INCLUDE_DOCS=OFF
               -DLIBCXX_ABI_NAMESPACE=__InternalSymbolizer
               -DLIBCXX_EXTRA_SITE_DEFINES=_LIBCPP_DISABLE_VISIBILITY_ANNOTATIONS|_LIBCXXABI_DISABLE_VISIBILITY_ANNOTATIONS
               "-DCMAKE_C_FLAGS_RELEASE=${LIBCXX_FLAGS_STR}"
               "-DCMAKE_CXX_FLAGS_RELEASE=${LIBCXX_FLAGS_STR}"
               "-DCMAKE_SHARED_LINKER_FLAGS=${LINK_FLAGS}"
               -DLIBCXXABI_ENABLE_ASSERTIONS=OFF
               -DLIBCXXABI_ENABLE_EXCEPTIONS=OFF
               -DLIBCXXABI_USE_LLVM_UNWINDER=OFF
               -DLIBCXXABI_ENABLE_SHARED=OFF
               -DLIBCXXABI_INCLUDE_TESTS=OFF
               -DLIBCXX_ENABLE_EXCEPTIONS=OFF
               -DLIBCXX_ENABLE_RTTI=OFF
               -DLIBCXX_ENABLE_SHARED=OFF
               -DLIBCXX_INCLUDE_TESTS=OFF
               -DLIBCXX_INCLUDE_BENCHMARKS=OFF
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target cxx cxxabi
    INSTALL_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target install-cxx install-cxxabi
    INSTALL_BYPRODUCTS "${LIBCXX_LIB}" "${LIBCXXABI_LIB}"
    DEPENDS ${SYMBOLIZER_TOOL_DEPS}
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    USES_TERMINAL_INSTALL TRUE
    LIST_SEPARATOR |
    EXCLUDE_FROM_ALL TRUE
  )

  set(CODEGEN_FLAGS ${BASE_FLAGS} -fno-rtti -fno-exceptions)
  set(LLVM_CFLAGS_STR "${BASE_FLAGS_STR} -fno-rtti -fno-exceptions -Wno-global-constructors")
  set(LLVM_CXXFLAGS_STR
      "-isystem ${LIBCXX_INSTALL}/include -isystem ${LIBCXX_INSTALL}/include/c++/v1 ${LLVM_CFLAGS_STR} -nostdinc++ -I${ZLIB_INSTALL}/include")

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
               "-DCMAKE_C_FLAGS_RELEASE=${LLVM_CFLAGS_STR}"
               "-DCMAKE_CXX_FLAGS_RELEASE=${LLVM_CXXFLAGS_STR}"
               "-DCMAKE_EXE_LINKER_FLAGS=${LINK_FLAGS} -stdlib=libc++ -L${LIBCXX_INSTALL}/lib"
               -DLLVM_TABLEGEN=${SYMBOLIZER_TBLGEN}
               -DLLVM_LIBDIR_SUFFIX=
               -DLLVM_TARGETS_TO_BUILD=
               -DLLVM_INCLUDE_TESTS=OFF
               -DLLVM_INCLUDE_BENCHMARKS=OFF
               -DLLVM_INCLUDE_EXAMPLES=OFF
               -DLLVM_INCLUDE_DOCS=OFF
               -DLLVM_INCLUDE_UTILS=OFF
               -DLLVM_ENABLE_ZLIB=FORCE_ON
               -DHAVE_ZLIB=1
               "-DZLIB_INCLUDE_DIR=${ZLIB_INSTALL}/include"
               "-DZLIB_LIBRARY=${ZLIB_LIB}"
               -DLLVM_ENABLE_ZSTD=OFF
               -DLLVM_ENABLE_THREADS=OFF
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target ${SYMBOLIZER_LLVM_LIBS}
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS ${LLVM_ARCHIVES}
    DEPENDS ${LIBCXX_TARGET} ${ZLIB_TARGET} ${SYMBOLIZER_TOOL_DEPS}
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    EXCLUDE_FROM_ALL TRUE
  )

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
              ${SYMBOLIZER_TOOL_DEPS}
      COMMENT "Compiling internal symbolizer ${src} (${arch})"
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
            "${LIBCXX_LIB}"
            "${LIBCXXABI_LIB}"
            ${LLVM_ARCHIVES}
            "${ZLIB_LIB}"
            ${SYMBOLIZER_TOOL_DEPS}
    COMMENT "Linking internal symbolizer bitcode (${arch})"
  )

  set(OPT_BC "${SYMBOLIZER_BUILD}/opt.bc")
  add_custom_command(
    OUTPUT "${OPT_BC}"
    COMMAND "${SYMBOLIZER_OPT}"
            -passes=internalize
            "-internalize-public-api-list=${SYMBOLIZER_API_CSV}"
            "${ALL_BC}"
            -o "${OPT_BC}"
    DEPENDS "${ALL_BC}" ${SYMBOLIZER_TOOL_DEPS}
    COMMENT "Internalizing internal symbolizer symbols (${arch})"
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
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${SYMBOLIZER_OBJ}" "${OUTPUT_OBJ}"
    DEPENDS "${OPT_BC}"
            "${SYMBOLIZER_API_FILE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/global_symbols.txt"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_global_symbols.cmake"
            ${SYMBOLIZER_TOOL_DEPS}
    COMMENT "Building and verifying internal symbolizer object (${arch})"
  )

  add_custom_target(RTSanitizerCommonSymbolizerInternalObj.${arch}
                    DEPENDS "${OUTPUT_OBJ}")

  set_property(TARGET RTSanitizerCommonSymbolizerInternal.${arch}
               PROPERTY IMPORTED_OBJECTS "${OUTPUT_OBJ}")
endforeach()
