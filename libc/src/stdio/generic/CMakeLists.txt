# Helper to only add the generic implementations if they aren't handled by a
# more specific implementation.
# TODO: This should probably be cleaned up and formalized.
function(add_generic_entrypoint_object name)
  if(NOT TARGET libc.src.stdio.${LIBC_TARGET_OS}.${name})
    add_entrypoint_object(
      ${name}
      ${ARGN}
    )
  endif()
endfunction()

add_generic_entrypoint_object(
  clearerr
  SRCS
    clearerr.cpp
  HDRS
    ../clearerr.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  clearerr_unlocked
  SRCS
    clearerr_unlocked.cpp
  HDRS
    ../clearerr_unlocked.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  feof
  SRCS
    feof.cpp
  HDRS
    ../feof.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  feof_unlocked
  SRCS
    feof_unlocked.cpp
  HDRS
    ../feof_unlocked.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  ferror
  SRCS
    ferror.cpp
  HDRS
    ../ferror.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  ferror_unlocked
  SRCS
    ferror_unlocked.cpp
  HDRS
    ../ferror_unlocked.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fileno
  SRCS
    fileno.cpp
  HDRS
    ../fileno.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.__support.libc_errno
)

# since this isn't an entrypoint we need to do these checks manually.
if(NOT TARGET libc.src.stdio.${LIBC_TARGET_OS}.fflush_internal AND
    TARGET libc.src.__support.File.file AND
    TARGET libc.src.__support.File.platform_file AND
    "libc.src.stdio.stdin" IN_LIST TARGET_LLVMLIBC_ENTRYPOINTS AND
    "libc.src.stdio.stdout" IN_LIST TARGET_LLVMLIBC_ENTRYPOINTS AND
    "libc.src.stdio.stderr" IN_LIST TARGET_LLVMLIBC_ENTRYPOINTS)
  add_object_library(
    fflush_internal
    SRCS
      fflush_internal.cpp
    HDRS
      ../fflush_internal.h
    DEPENDS
      libc.hdr.types.FILE
      libc.src.__support.error_or
      libc.src.__support.File.file
      libc.src.__support.File.platform_file
      libc.src.stdio.stdin
      libc.src.stdio.stdout
      libc.src.stdio.stderr
  )
endif()

add_generic_entrypoint_object(
  fseek
  SRCS
    fseek.cpp
  HDRS
    ../fseek.h
  DEPENDS
    libc.src.errno.errno
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fgetpos
  SRCS
    fgetpos.cpp
  HDRS
    ../fgetpos.h
  DEPENDS
    libc.hdr.types.FILE
    libc.hdr.types.fpos_t
    libc.hdr.types.mbstate_t
    libc.src.__support.CPP.type_traits
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.__support.common
    libc.src.__support.error_or
    libc.src.__support.libc_errno
    libc.src.__support.macros.null_check
    libc.src.__support.wchar.mbstate
    libc.src.string.memory_utils.inline_memcpy
    libc.src.string.memory_utils.inline_memset
)

add_generic_entrypoint_object(
  fsetpos
  SRCS
    fsetpos.cpp
  HDRS
    ../fsetpos.h
  DEPENDS
    libc.hdr.types.FILE
    libc.hdr.types.fpos_t
    libc.hdr.types.mbstate_t
    libc.src.__support.CPP.type_traits
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.__support.common
    libc.src.__support.error_or
    libc.src.__support.libc_errno
    libc.src.__support.macros.null_check
    libc.src.__support.wchar.mbstate
    libc.src.string.memory_utils.inline_memcpy
)

add_generic_entrypoint_object(
  rewind
  SRCS
    rewind.cpp
  HDRS
    ../rewind.h
  DEPENDS
    libc.src.errno.errno
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.__support.macros.null_check
)

add_generic_entrypoint_object(
  ftell
  SRCS
    ftell.cpp
  HDRS
    ../ftell.h
  DEPENDS
    libc.src.errno.errno
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fseeko
  SRCS
    fseeko.cpp
  HDRS
    ../fseeko.h
  DEPENDS
    libc.src.errno.errno
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  ftello
  SRCS
    ftello.cpp
  HDRS
    ../ftello.h
  DEPENDS
    libc.src.errno.errno
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fopen
  SRCS
    fopen.cpp
  HDRS
    ../fopen.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  freopen
  SRCS
    freopen.cpp
  HDRS
    ../freopen.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.errno.errno
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.__support.common
    libc.src.__support.macros.config
    libc.src.__support.macros.null_check
)

add_generic_entrypoint_object(
  fclose
  SRCS
    fclose.cpp
  HDRS
    ../fclose.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.errno.errno
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fread_unlocked
  SRCS
    fread_unlocked.cpp
  HDRS
    ../fread_unlocked.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fread
  SRCS
    fread.cpp
  HDRS
    ../fread.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

if(NOT TARGET libc.src.stdio.${LIBC_TARGET_OS}.perror_internal AND
    TARGET libc.src.__support.File.file AND
    TARGET libc.src.__support.File.platform_file AND
    "libc.src.stdio.stderr" IN_LIST TARGET_LLVMLIBC_ENTRYPOINTS)
  add_object_library(
    perror_internal
    SRCS
      perror_internal.cpp
    HDRS
      ../perror_internal.h
    DEPENDS
      libc.src.__support.CPP.span
      libc.src.__support.CPP.string_view
      libc.src.__support.File.file
      libc.src.__support.File.file_io_result
      libc.src.__support.File.platform_file
      libc.src.__support.macros.config
      libc.src.stdio.stderr
  )
endif()

add_generic_entrypoint_object(
  fputs
  SRCS
    fputs.cpp
  HDRS
    ../fputs.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  puts
  SRCS
    puts.cpp
  HDRS
    ../puts.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.stdio.stdout
)

add_generic_entrypoint_object(
  fwrite_unlocked
  SRCS
    fwrite_unlocked.cpp
  HDRS
    ../fwrite_unlocked.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fwrite
  SRCS
    fwrite.cpp
  HDRS
    ../fwrite.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fputc
  SRCS
    fputc.cpp
  HDRS
    ../fputc.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  putc
  SRCS
    putc.cpp
  HDRS
    ../putc.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  putc_unlocked
  SRCS
    putc_unlocked.cpp
  HDRS
    ../putc_unlocked.h
  DEPENDS
    libc.hdr.types.FILE
    libc.hdr.types.size_t
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.errno.errno
)

add_generic_entrypoint_object(
  putchar
  SRCS
    putchar.cpp
  HDRS
    ../putchar.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  putchar_unlocked
  SRCS
    putchar_unlocked.cpp
  HDRS
    ../putchar_unlocked.h
  DEPENDS
    libc.hdr.types.FILE
    libc.hdr.types.size_t
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.errno.errno
    libc.src.stdio.stdout
)

add_generic_entrypoint_object(
  fgetc
  SRCS
    fgetc.cpp
  HDRS
    ../fgetc.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  fgetc_unlocked
  SRCS
    fgetc_unlocked.cpp
  HDRS
    ../fgetc_unlocked.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  getc
  SRCS
    getc.cpp
  HDRS
    ../getc.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  getc_unlocked
  SRCS
    getc_unlocked.cpp
  HDRS
    ../getc_unlocked.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  getchar
  SRCS
    getchar.cpp
  HDRS
    ../getchar.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  getchar_unlocked
  SRCS
    getchar_unlocked.cpp
  HDRS
    ../getchar_unlocked.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

list(APPEND fprintf_deps
  libc.hdr.types.FILE
  libc.src.__support.arg_list
  libc.src.__support.CPP.limits
  libc.src.__support.libc_errno
  libc.src.__support.printf_core.vfprintf_internal
  libc.src.__support.printf_core.core_structs
  libc.src.__support.printf_core.error_mapper
)

if(LLVM_LIBC_FULL_BUILD)
  list(APPEND fprintf_deps
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
  )
endif()

# Copy the deps for printf_deps
set(printf_deps ${fprintf_deps})

if(LLVM_LIBC_FULL_BUILD)
  list(APPEND printf_deps
    libc.src.stdio.stdout
  )
endif()

if(LIBC_CONF_PRINTF_MODULAR AND NOT LIBC_TARGET_OS_IS_BAREMETAL)
  message(FATAL_ERROR "modular printf is only supported in baremetal stdio")
endif()

add_generic_entrypoint_object(
  printf
  SRCS
    printf.cpp
  HDRS
    ../printf.h
  DEPENDS
    ${printf_deps}
)

add_generic_entrypoint_object(
  vprintf
  SRCS
    vprintf.cpp
  HDRS
    ../vprintf.h
  DEPENDS
    ${printf_deps}
)

add_generic_entrypoint_object(
  fprintf
  SRCS
    fprintf.cpp
  HDRS
    ../fprintf.h
  DEPENDS
    ${fprintf_deps}
)

add_generic_entrypoint_object(
  vfprintf
  SRCS
    vfprintf.cpp
  HDRS
    ../vfprintf.h
  DEPENDS
    ${fprintf_deps}
)

list(APPEND scanf_deps
  libc.src.__support.arg_list
  libc.src.stdio.scanf_core.vfscanf_internal
  libc.hdr.types.FILE
)

if(LLVM_LIBC_FULL_BUILD AND NOT LIBC_TARGET_OS_IS_GPU)
  list(APPEND scanf_deps
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.stdio.stdin
  )
endif()

add_generic_entrypoint_object(
  fscanf
  SRCS
    fscanf.cpp
  HDRS
    ../fscanf.h
  DEPENDS
    ${scanf_deps}
)

add_generic_entrypoint_object(
  vfscanf
  SRCS
    vfscanf.cpp
  HDRS
    ../vfscanf.h
  DEPENDS
    ${scanf_deps}
)

add_generic_entrypoint_object(
  scanf
  SRCS
    scanf.cpp
  HDRS
    ../scanf.h
  DEPENDS
    ${scanf_deps}
)

add_generic_entrypoint_object(
  vscanf
  SRCS
    vscanf.cpp
  HDRS
    ../vscanf.h
  DEPENDS
    ${scanf_deps}
)

add_generic_entrypoint_object(
  fgets
  SRCS
    fgets.cpp
  HDRS
    ../fgets.h
  DEPENDS
    libc.src.errno.errno
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

if(TARGET libc.src.__support.File.file)
  add_header_library(
    getdelim_impl
    HDRS
      getdelim_impl.h
    DEPENDS
      libc.hdr.errno_macros
      libc.hdr.types.size_t
      libc.hdr.types.ssize_t
      libc.src.__support.CPP.limits
      libc.src.__support.CPP.new
      libc.src.__support.CPP.unique_ptr
      libc.src.__support.File.file
      libc.src.__support.checked_ptr
      libc.src.__support.error_or
      libc.src.__support.macros.attributes
      libc.src.__support.macros.config
      libc.src.__support.macros.optimization
      libc.src.string.memory_utils.inline_memcpy
  )
endif()

add_generic_entrypoint_object(
  getdelim
  SRCS
    getdelim.cpp
  HDRS
    ../getdelim.h
  DEPENDS
    .getdelim_impl
    libc.hdr.types.FILE
    libc.hdr.types.size_t
    libc.hdr.types.ssize_t
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.__support.common
    libc.src.__support.libc_errno
    libc.src.__support.macros.config
    libc.src.__support.macros.null_check
)

add_generic_entrypoint_object(
  getline
  SRCS
    getline.cpp
  HDRS
    ../getline.h
  DEPENDS
    .getdelim_impl
    libc.hdr.types.FILE
    libc.hdr.types.size_t
    libc.hdr.types.ssize_t
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
    libc.src.__support.common
    libc.src.__support.libc_errno
    libc.src.__support.macros.config
    libc.src.__support.macros.null_check
)

add_generic_entrypoint_object(
  ungetc
  SRCS
    ungetc.cpp
  HDRS
    ../ungetc.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.__support.File.platform_file
)

add_generic_entrypoint_object(
  stdin
  SRCS
    stdin.cpp
  HDRS
    ../stdin.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.stdio.stdin
)

add_generic_entrypoint_object(
  stdout
  SRCS
    stdout.cpp
  HDRS
    ../stdout.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.stdio.stdout
)

add_generic_entrypoint_object(
  stderr
  SRCS
    stderr.cpp
  HDRS
    ../stderr.h
  DEPENDS
    libc.hdr.types.FILE
    libc.src.__support.File.file
    libc.src.stdio.stderr
)
