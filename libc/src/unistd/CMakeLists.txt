if(NOT TARGET libc.src.__support.OSUtil.osutil)
  message(STATUS "libc.src.__support.OSUtil.osutil is not avaiable. "
    "Skip unistd targets.")
  return()
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
endif()

add_entrypoint_object(
  _exit
  SRCS
    _exit.cpp
  HDRS
    _exit.h
  DEPENDS
    libc.include.unistd
    libc.src.__support.OSUtil.osutil
)

add_entrypoint_object(
  alarm
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.alarm
)

add_entrypoint_object(
  access
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.access
)

add_entrypoint_object(
  chdir
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.chdir
)

add_entrypoint_object(
  chown
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.chown
)

add_entrypoint_object(
  chroot
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.chroot
)

add_entrypoint_object(
  confstr
  SRCS
    confstr.cpp
  HDRS
    confstr.h
  DEPENDS
    libc.hdr.errno_macros
    libc.hdr.types.size_t
    libc.hdr.unistd_macros
    libc.src.__support.common
    libc.src.__support.libc_errno
    libc.src.__support.macros.config
    libc.src.errno.errno
)

add_entrypoint_object(
  close
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.close
)

add_entrypoint_object(
  close_range
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.close_range
)

add_entrypoint_object(
  copy_file_range
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.copy_file_range
)

add_entrypoint_object(
  dup
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.dup
)

add_entrypoint_object(
  dup2
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.dup2
)

add_entrypoint_object(
  dup3
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.dup3
)

add_entrypoint_object(
  faccessat
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.faccessat
)

add_entrypoint_object(
  fchdir
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fchdir
)

add_entrypoint_object(
  fchown
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fchown
)

add_entrypoint_object(
  fchownat
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fchownat
)

add_entrypoint_object(
  fdatasync
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fdatasync
)

add_entrypoint_object(
  fork
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fork
)

add_entrypoint_object(
  fpathconf
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fpathconf
)

add_entrypoint_object(
  execl
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.execl
)

add_entrypoint_object(
  execle
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.execle
)

add_entrypoint_object(
  execlp
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.execlp
)

add_entrypoint_object(
  execv
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.execv
)

add_entrypoint_object(
  execve
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.execve
)

add_entrypoint_object(
  execvp
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.execvp
)

add_entrypoint_object(
  execvpe
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.execvpe
)

add_entrypoint_object(
  fexecve
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fexecve
)

add_entrypoint_object(
  fsync
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fsync
)

add_entrypoint_object(
  ftruncate
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.ftruncate
)

add_entrypoint_object(
  getcwd
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getcwd
)

add_entrypoint_object(
  getegid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getegid
)

add_entrypoint_object(
  getgroups
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getgroups
)

add_entrypoint_object(
  gethostid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.gethostid
)

add_entrypoint_object(
  gethostname
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.gethostname
)

add_entrypoint_object(
  getpagesize
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getpagesize
)

add_entrypoint_object(
  getpgid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getpgid
)

add_entrypoint_object(
  getpgrp
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getpgrp
)

add_entrypoint_object(
  getpid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getpid
)

add_entrypoint_object(
  getppid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getppid
)

add_entrypoint_object(
  getresgid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getresgid
)

add_entrypoint_object(
  getresuid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getresuid
)

add_entrypoint_object(
  getsid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getsid
)

add_entrypoint_object(
  geteuid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.geteuid
)

add_entrypoint_object(
  getuid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getuid
)

add_entrypoint_object(
  getgid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getgid
)

add_entrypoint_object(
  isatty
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.isatty
)

add_entrypoint_object(
  lchown
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.lchown
)

add_entrypoint_object(
  link
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.link
)

add_entrypoint_object(
  linkat
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.linkat
)

add_entrypoint_object(
  lockf
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.lockf
)

add_entrypoint_object(
  lseek
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.lseek
)

add_entrypoint_object(
  nice
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.nice
)

add_entrypoint_object(
  pathconf
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pathconf
)

add_entrypoint_object(
  pause
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pause
)

add_entrypoint_object(
  pipe
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pipe
)

add_entrypoint_object(
  pipe2
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pipe2
)

add_entrypoint_object(
  posix_close
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.posix_close
)

add_entrypoint_object(
  pread
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pread
)

add_entrypoint_object(
  pwrite
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.pwrite
)

add_entrypoint_object(
  read
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.read
)

add_entrypoint_object(
  readlink
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.readlink
)

add_entrypoint_object(
  readlinkat
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.readlinkat
)

add_entrypoint_object(
  rmdir
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.rmdir
)

add_entrypoint_object(
  setdomainname
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setdomainname
)

add_entrypoint_object(
  setegid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setegid
)

add_entrypoint_object(
  seteuid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.seteuid
)

add_entrypoint_object(
  setgid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setgid
)

add_entrypoint_object(
  setpgid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setpgid
)

add_entrypoint_object(
  setregid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setregid
)

add_entrypoint_object(
  setresgid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setresgid
)

add_entrypoint_object(
  setreuid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setreuid
)

add_entrypoint_object(
  setresuid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setresuid
)

add_entrypoint_object(
  setsid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setsid
)

add_entrypoint_object(
  setuid
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.setuid
)

add_entrypoint_object(
  sleep
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sleep
)

add_entrypoint_object(
  symlink
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.symlink
)

add_entrypoint_object(
  symlinkat
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.symlinkat
)

add_entrypoint_object(
  syscall
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.syscall
)

add_entrypoint_object(
  sync
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sync
)

add_entrypoint_object(
  syncfs
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.syncfs
)

add_entrypoint_object(
  sysconf
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.sysconf
)

add_entrypoint_object(
  tcgetpgrp
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.tcgetpgrp
)

add_entrypoint_object(
  tcsetpgrp
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.tcsetpgrp
)

add_entrypoint_object(
  truncate
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.truncate
)

add_entrypoint_object(
  unlink
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.unlink
)

add_entrypoint_object(
  unlinkat
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.unlinkat
)

add_entrypoint_object(
  usleep
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.usleep
)

add_entrypoint_object(
  write
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.write
)

add_entrypoint_object(
  environ
  SRCS
    environ.cpp
  HDRS
    environ.h
  DEPENDS
    libc.src.__support.common
    libc.src.__support.macros.config
)

add_entrypoint_object(
  getopt
  SRCS
    getopt.cpp
  HDRS
    getopt.h
  DEPENDS
    libc.include.unistd
    libc.hdr.unistd_macros
    libc.hdr.types.FILE
    libc.src.__support.common
    libc.src.__support.macros.config
    libc.src.__support.CPP.optional
    libc.src.__support.CPP.string_view
    libc.src.__support.File.file
    libc.src.stdio.fprintf
    libc.src.stdio.stderr
)

add_entrypoint_object(
  swab
  SRCS
    swab.cpp
  HDRS
    swab.h
  DEPENDS
    libc.include.unistd
    libc.src.__support.CPP.optional
)

# These aren't actual external per-se, but this is just an easy way to create
# targets that don't do anything. They exist to be referenced in entrypoints.txt
# so that the header will properly expose their definitions. Their declaration
# is in getopt.cpp.
add_entrypoint_external(
  optarg
)

add_entrypoint_external(
  optind
)

add_entrypoint_external(
  optopt
)

add_entrypoint_external(
  opterr
)

add_entrypoint_object(
  gettid
  SRCS
    gettid.cpp
  HDRS
    gettid.h
  DEPENDS
    libc.src.__support.threads.identifier
)

add_entrypoint_object(
  getentropy
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.getentropy
)
