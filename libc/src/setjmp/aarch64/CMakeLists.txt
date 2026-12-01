include(CMakePushCheckState)

if(LIBC_CONF_SETJMP_AARCH64_RESTORE_PLATFORM_REGISTER)
  libc_set_definition(setjmp_config_options "LIBC_COPT_SETJMP_AARCH64_RESTORE_PLATFORM_REGISTER")
endif()

add_entrypoint_object(
  setjmp
  SRCS
    setjmp.cpp
  HDRS
    ../setjmp_impl.h
  COMPILE_OPTIONS
    "${setjmp_config_options}"
  DEPENDS
    libc.hdr.types.jmp_buf
)

add_entrypoint_object(
  longjmp
  SRCS
    longjmp.cpp
  HDRS
    ../longjmp.h
  COMPILE_OPTIONS
    "${setjmp_config_options}"
  DEPENDS
    libc.hdr.types.jmp_buf
)

add_entrypoint_object(
  sigsetjmp
  SRCS
    sigsetjmp.cpp
  HDRS
    ../sigsetjmp.h
  DEPENDS
    libc.hdr.types.sigjmp_buf
    libc.hdr.types.sigset_t
    libc.hdr.offsetof_macros
    libc.src.setjmp.sigsetjmp_epilogue
    libc.src.setjmp.setjmp
)

# Build setjmp and longjmp again in each branch protection mode that the
# compiler supports. This lets the tests cover all of these modes, whichever
# one the rest of the libc is built in.
cmake_push_check_state()
string(JOIN " " CMAKE_REQUIRED_FLAGS
  ${CMAKE_REQUIRED_FLAGS}
  ${LIBC_COMPILE_OPTIONS_DEFAULT}
)
foreach(mode none standard bti pac-ret+leaf pac-ret+b-key pac-ret+leaf+b-key)
  string(MAKE_C_IDENTIFIER ${mode} mode_name)
  string(TOUPPER LIBC_CC_SUPPORTS_BRANCH_PROTECTION_${mode_name} mode_supported)
  check_cxx_compiler_flag(-mbranch-protection=${mode} ${mode_supported})
  if(NOT ${mode_supported})
    continue()
  endif()
  set_property(GLOBAL APPEND PROPERTY setjmp_branch_protection_modes ${mode})

  add_entrypoint_object(
    setjmp_branch_protection_${mode_name}
    NAME
      setjmp
    SRCS
      setjmp.cpp
    HDRS
      ../setjmp_impl.h
    COMPILE_OPTIONS
      ${setjmp_config_options}
      -mbranch-protection=${mode}
    DEPENDS
      libc.hdr.types.jmp_buf
  )

  add_entrypoint_object(
    longjmp_branch_protection_${mode_name}
    NAME
      longjmp
    SRCS
      longjmp.cpp
    HDRS
      ../longjmp.h
    COMPILE_OPTIONS
      ${setjmp_config_options}
      -mbranch-protection=${mode}
    DEPENDS
      libc.hdr.types.jmp_buf
  )
endforeach()
cmake_pop_check_state()
