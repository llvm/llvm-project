# Builds self-contained object files with symbolization code.
#
# Symbols exported by the object files will be used by Sanitizer runtime
# libraries to symbolize code/data in-process.
#
# If you want to use a local copy of zlib, set
# COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC. zlib can be downloaded from
# http://www.zlib.net.
#
# Only Linux runtimes builds with Ninja are supported.
#
# FIXME: We should really be using a simpler approach to building this object
# file. Conceptually, we want to be doing "ld -r" followed by "objcopy -G" to
# create a relocatable object file with only our entry points exposed. However,
# this does not work at present, see
# https://github.com/llvm/llvm-project/issues/30098.

include(ExternalProject)

# The ZLIB_SRC environment variable is deprecated, use
# COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC instead.
set(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC "$ENV{ZLIB_SRC}" CACHE PATH
    "Local zlib source for the internal symbolizer. If empty, zlib is downloaded.")
mark_as_advanced(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC)
if(COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC)
  set(ZLIB_SOURCE URL "${COMPILER_RT_INTERNAL_SYMBOLIZER_ZLIB_SRC}")
else()
  set(ZLIB_SOURCE GIT_REPOSITORY https://github.com/madler/zlib.git
                  GIT_TAG master
                  GIT_SHALLOW TRUE)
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

# llvm-libc functions to use instead of the ones from the host libc. Do not add
# functions which share state with the process, like pthread.
set(SYMBOLIZER_LIBC_ENTRYPOINTS
  libc.src.ctype.isalpha
  libc.src.fcntl.open
  libc.src.stdio.snprintf
  libc.src.stdlib.qsort
  libc.src.stdlib.strtof
  libc.src.string.memchr
  libc.src.string.memcmp
  libc.src.string.memcpy
  libc.src.string.memmove
  libc.src.string.memset
  libc.src.string.strerror_r
  libc.src.string.strlen
  libc.src.strings.bcmp
  libc.src.sys.auxv.getauxval
  libc.src.sys.mman.madvise
  libc.src.sys.mman.mmap
  libc.src.sys.mman.munmap
  libc.src.sys.mman.posix_madvise
  libc.src.sys.stat.fstat
  libc.src.sys.stat.lstat
  libc.src.sys.stat.stat
  libc.src.unistd.access
  libc.src.unistd.close
  libc.src.unistd.getcwd
  libc.src.unistd.isatty
  libc.src.unistd.lseek
  libc.src.unistd.pread
  libc.src.unistd.read
  libc.src.unistd.readlink
  libc.src.unistd.syscall
  libc.src.unistd.unlink
  libc.src.unistd.write
)
string(JOIN "|" SYMBOLIZER_LIBC_ENTRYPOINTS ${SYMBOLIZER_LIBC_ENTRYPOINTS})

set(SYMBOLIZER_API_LIST
  __sanitizer_symbolize_code
  __sanitizer_symbolize_data
  __sanitizer_symbolize_frame
  __sanitizer_symbolize_flush
  __sanitizer_symbolize_demangle
  __sanitizer_symbolize_set_demangle
  __sanitizer_symbolize_set_inline_frames
)
list(TRANSFORM SYMBOLIZER_API_LIST PREPEND "--keep-global-symbol="
     OUTPUT_VARIABLE KEEP_GLOBAL_SYMBOLS)
list(TRANSFORM SYMBOLIZER_API_LIST PREPEND "--undefined="
     OUTPUT_VARIABLE UNDEFINED_SYMBOLS)
string(JOIN "," SYMBOLIZER_API_LIST ${SYMBOLIZER_API_LIST})

# Calls to these use names even if the functions are private. Rename them to not
# confuse with interceptors.
set(RENAME_LIBCALLS memcpy memmove memset)
list(TRANSFORM RENAME_LIBCALLS REPLACE "(.+)" "--redefine-sym=\\1=__symbolizer_\\1")

set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR})

foreach(arch ${INTERNAL_SYMBOLIZER_SUPPORTED_ARCH})
  set(NAME RTSanitizerCommonSymbolizerInternal)
  set(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${NAME}.${arch}.o)
  set(BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/${NAME}.${arch})
  set(ZLIB_BUILD ${BUILD_DIR}/zlib/build)
  set(LIBCXX_INSTALL ${BUILD_DIR}/libcxx)
  set(LLVM_BUILD ${BUILD_DIR}/llvm/build)

  get_compiler_rt_target(${arch} TARGET_TRIPLE)
  get_target_flags_for_arch(${arch} FLAGS)
  list(APPEND FLAGS -fPIC -flto -Oz -g0 -DNDEBUG -target ${TARGET_TRIPLE} -Wno-unused-command-line-argument)
  # Save space, stack traces through the symbolizer are not needed.
  list(APPEND FLAGS -fno-unwind-tables -fno-asynchronous-unwind-tables)
  if(arch STREQUAL "aarch64")
    # Avoid calls to __aarch64_* helpers from builtins.
    list(APPEND FLAGS -mno-outline-atomics)
  endif()
  # llvm-libc with -Oz calls __ashlti3.
  string(JOIN " " LIBC_FLAGS ${FLAGS})
  string(REPLACE "-Oz" "-Os" LIBC_FLAGS "${LIBC_FLAGS}")
  string(JOIN " " LIBCXX_FLAGS ${FLAGS} -Wno-macro-redefined)
  string(JOIN " " ZLIB_FLAGS ${FLAGS} -Wno-deprecated-non-prototype -fuse-ld=lld)

  set(LINKFLAGS "-fuse-ld=lld -target ${TARGET_TRIPLE}")

  # Build zlib.
  ExternalProject_Add(${NAME}Zlib.${arch}
    PREFIX ${BUILD_DIR}/zlib
    SOURCE_DIR ${ZLIB_BUILD}
    ${ZLIB_SOURCE}
    UPDATE_COMMAND ""
    BUILD_IN_SOURCE TRUE
    CMAKE_ARGS -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
               -DCMAKE_AR=${LLVM_TOOLS_BINARY_DIR}/llvm-ar
               -DCMAKE_RANLIB=/bin/true
               # -Oz is in the flags.
               -DCMAKE_BUILD_TYPE=Release
               -DCMAKE_C_FLAGS_RELEASE=
               "-DCMAKE_C_FLAGS=${ZLIB_FLAGS}"
    BUILD_COMMAND ${CMAKE_COMMAND} --build . --target zlibstatic
    BUILD_BYPRODUCTS ${ZLIB_BUILD}/libz.a
    INSTALL_COMMAND ""
  )

  # Build and install libcxxabi and libcxx.
  add_custom_libcxx(${NAME}Libcxx.${arch} ${LIBCXX_INSTALL}
    CMAKE_ARGS -DCMAKE_C_COMPILER_TARGET=${TARGET_TRIPLE}
               -DCMAKE_CXX_COMPILER_TARGET=${TARGET_TRIPLE}
               -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_CXX_COMPILER_WORKS=ON
               -DLIBCXX_ABI_NAMESPACE=__InternalSymbolizer
               -DLIBCXX_EXTRA_SITE_DEFINES=_LIBCPP_DISABLE_VISIBILITY_ANNOTATIONS|_LIBCXXABI_DISABLE_VISIBILITY_ANNOTATIONS
               "-DCMAKE_C_FLAGS_RELEASE=${LIBCXX_FLAGS}"
               "-DCMAKE_CXX_FLAGS_RELEASE=${LIBCXX_FLAGS}"
               -DLIBCXXABI_ENABLE_ASSERTIONS=OFF
               -DLIBCXXABI_ENABLE_EXCEPTIONS=OFF
               -DLIBCXX_ENABLE_EXCEPTIONS=OFF
               -DLIBCXX_ENABLE_RTTI=OFF
               # Undo defaults of add_custom_libcxx.
               -DLIBCXXABI_HERMETIC_STATIC_LIBRARY=OFF
               -DLIBCXX_HERMETIC_STATIC_LIBRARY=OFF
               -DLIBCXX_ENABLE_STATIC_ABI_LIBRARY=OFF
  )

  list(APPEND FLAGS -fno-rtti -fno-exceptions)
  set(LLVM_CFLAGS ${FLAGS} -Wno-global-constructors)
  set(LLVM_CXXFLAGS -isystem ${LIBCXX_INSTALL}/include -isystem ${LIBCXX_INSTALL}/include/c++/v1 ${LLVM_CFLAGS} -nostdinc++ -I${ZLIB_BUILD})
  string(JOIN " " LLVM_CFLAGS_STR ${LLVM_CFLAGS})
  string(JOIN " " LLVM_CXXFLAGS_STR ${LLVM_CXXFLAGS})

  # Build LLVM.
  list(TRANSFORM SYMBOLIZER_LLVM_LIBS REPLACE "(.+)" "${LLVM_BUILD}/lib/lib\\1.a"
       OUTPUT_VARIABLE LLVM_ARCHIVES)
  ExternalProject_Add(${NAME}LLVM.${arch}
    DEPENDS ${NAME}Zlib.${arch} ${NAME}Libcxx.${arch}
    PREFIX ${BUILD_DIR}/llvm
    SOURCE_DIR ${LLVM_MAIN_SRC_DIR}
    BINARY_DIR ${LLVM_BUILD}
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release
               -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_CXX_COMPILER_WORKS=ON
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
               -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
               -DLLVM_ENABLE_LIBCXX=ON
               "-DCMAKE_C_FLAGS_RELEASE=${LLVM_CFLAGS_STR}"
               "-DCMAKE_CXX_FLAGS_RELEASE=${LLVM_CXXFLAGS_STR}"
               "-DCMAKE_EXE_LINKER_FLAGS=${LINKFLAGS} -stdlib=libc++ -L${LIBCXX_INSTALL}/lib"
               -DLLVM_TABLEGEN=${LLVM_TOOLS_BINARY_DIR}/llvm-tblgen
               -DLLVM_INCLUDE_TESTS=OFF
               # Use zlib from above, even if there is no system zlib.
               -DLLVM_ENABLE_ZLIB=FORCE_ON
               -DHAVE_ZLIB=1
               -DZLIB_INCLUDE_DIR=${ZLIB_BUILD}
               -DZLIB_LIBRARY=${ZLIB_BUILD}/libz.a
               -DLLVM_ENABLE_ZSTD=OFF
               -DLLVM_ENABLE_THREADS=OFF
               -DLLVM_ENABLE_UNWIND_TABLES=OFF
               # Sanitizers handle crashes and print stack traces themselves.
               -DLLVM_ENABLE_BACKTRACES=OFF
    # Do not reconfigure after each build of libc++.
    CONFIGURE_HANDLED_BY_BUILD TRUE
    BUILD_COMMAND ${CMAKE_COMMAND} --build . --target ${SYMBOLIZER_LLVM_LIBS}
    BUILD_ALWAYS TRUE
    BUILD_BYPRODUCTS ${LLVM_ARCHIVES}
    INSTALL_COMMAND ""
    USES_TERMINAL_BUILD TRUE
  )

  # Build llvm-libc.
  set(LIBC_BUILD ${BUILD_DIR}/libc/build)
  set(LIBC_ARCHIVE ${LIBC_BUILD}/libc/lib/libllvmsymbolizer.a)
  ExternalProject_Add(${NAME}Libc.${arch}
    PREFIX ${BUILD_DIR}/libc
    SOURCE_DIR ${LLVM_MAIN_SRC_DIR}/../runtimes
    BINARY_DIR ${LIBC_BUILD}
    CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release
               -DLLVM_ENABLE_RUNTIMES=libc
               -DCMAKE_C_COMPILER_WORKS=ON
               -DCMAKE_CXX_COMPILER_WORKS=ON
               -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
               -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
               -DCMAKE_AR=${LLVM_TOOLS_BINARY_DIR}/llvm-ar
               -DCMAKE_RANLIB=/bin/true
               "-DCMAKE_C_FLAGS_RELEASE=${LIBC_FLAGS}"
               "-DCMAKE_CXX_FLAGS_RELEASE=${LIBC_FLAGS}"
               -DCMAKE_EXE_LINKER_FLAGS=${LINKFLAGS}
               -DLLVM_INCLUDE_TESTS=OFF
               # Only the listed functions, compatible with the host libc.
               -DLLVM_LIBC_FULL_BUILD=OFF
               -DLLVM_LIBC_ENABLE_MINOR_VARIANT=ON
               -DLLVM_LIBC_SUBARCHIVE_NAME=symbolizer
               -DLLVM_LIBC_SUBARCHIVE_ENTRYPOINTS=${SYMBOLIZER_LIBC_ENTRYPOINTS}
               -DLIBC_CONF_ENABLE_STRONG_STACK_PROTECTOR=OFF
               # Avoid large tables.
               -DLIBC_CONF_PRINTF_FLOAT_TO_STR_USE_DYADIC_FLOAT=ON
               -DLIBC_CONF_PRINTF_FLOAT_TO_STR_NO_SPECIALIZE_LD=ON
               -DLIBC_CONF_STRTOFLOAT_DISABLE_EISEL_LEMIRE=ON
    LIST_SEPARATOR |
    BUILD_COMMAND ${CMAKE_COMMAND} --build . --target symbolizer
    BUILD_ALWAYS TRUE
    BUILD_BYPRODUCTS ${LIBC_ARCHIVE}
    INSTALL_COMMAND ""
    USES_TERMINAL_BUILD TRUE
  )

  # The nested builds do not notice a new clang.
  foreach(project ${NAME}Zlib.${arch} ${NAME}Libcxx.${arch} ${NAME}LLVM.${arch} ${NAME}Libc.${arch})
    ExternalProject_Add_Step(${project} clean-old-compiler
      COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target clean
      DEPENDS ${CMAKE_C_COMPILER}
      DEPENDEES configure
      DEPENDERS build
    )
  endforeach()

  set(SYMBOLIZER_FLAGS ${LLVM_CXXFLAGS} -I${LLVM_MAIN_SRC_DIR}/include -I${LLVM_BUILD}/include -std=c++17)
  set(LIBS ${LIBCXX_INSTALL}/lib/libc++.a
           ${LIBCXX_INSTALL}/lib/libc++abi.a
           ${LLVM_ARCHIVES}
           ${ZLIB_BUILD}/libz.a
           ${LIBC_ARCHIVE})
  add_custom_command(OUTPUT ${OUTPUT}
    DEPENDS sanitizer_elf_only.cpp
            sanitizer_malloc.cpp
            sanitizer_symbolize.cpp
            sanitizer_wrappers.cpp
            ${NAME}LLVM.${arch}
            ${NAME}Libc.${arch}
            ${LIBS}
            ${CMAKE_CXX_COMPILER}
            ${LLVM_TOOLS_BINARY_DIR}/ld.lld
            ${LLVM_TOOLS_BINARY_DIR}/opt
            ${LLVM_TOOLS_BINARY_DIR}/llvm-objcopy
    WORKING_DIRECTORY ${BUILD_DIR}
    COMMAND ${CMAKE_CXX_COMPILER} ${SYMBOLIZER_FLAGS} ${SRC_DIR}/sanitizer_elf_only.cpp ${SRC_DIR}/sanitizer_malloc.cpp ${SRC_DIR}/sanitizer_symbolize.cpp ${SRC_DIR}/sanitizer_wrappers.cpp -c
    # Merge the object files together. The linker takes only the needed archive
    # members, and libc++ members ask for unavailable dependent libraries.
    # Our object files go first to override functions from the libraries.
    COMMAND ${LLVM_TOOLS_BINARY_DIR}/ld.lld -r --lto-emit-llvm --lto-O0 --no-dependent-libraries --allow-multiple-definition ${UNDEFINED_SYMBOLS} sanitizer_elf_only.o sanitizer_malloc.o sanitizer_symbolize.o sanitizer_wrappers.o ${LIBS} -o all.bc
    COMMAND ${LLVM_TOOLS_BINARY_DIR}/opt -passes=internalize -internalize-public-api-list=${SYMBOLIZER_API_LIST} all.bc -o opt.bc
    # llvm-objcopy breaks the address-significance table, and lld warns about it.
    COMMAND ${CMAKE_C_COMPILER} ${FLAGS} -fno-lto -fno-addrsig -c opt.bc -o ${OUTPUT}
    # internalize keeps symbols with __attribute__((retain)), like in zlib.
    COMMAND ${LLVM_TOOLS_BINARY_DIR}/llvm-objcopy --strip-unneeded ${KEEP_GLOBAL_SYMBOLS} ${RENAME_LIBCALLS} ${OUTPUT}
    COMMENT "Building internal symbolizer for ${arch}"
    VERBATIM
  )

  add_custom_target(${NAME}Obj.${arch} DEPENDS ${OUTPUT})

  set_property(TARGET ${NAME}.${arch} PROPERTY IMPORTED_OBJECTS ${OUTPUT})
endforeach()
