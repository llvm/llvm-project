add_libc_testsuite(libc-setjmp-tests)

# Skip setjmp tests under sanitizers
if(LLVM_USE_SANITIZER)
  return()
endif()

add_libc_test(
  setjmp_test
  SUITE
    libc-setjmp-tests
  SRCS
    setjmp_test.cpp
  CXX_STANDARD
    20
  DEPENDS
    libc.hdr.limits_macros
    libc.src.__support.macros.attributes
    libc.src.__support.macros.properties.architectures
    libc.src.setjmp.longjmp
    libc.src.setjmp.setjmp
)

# On AArch64, also run the tests in each branch protection mode, against
# setjmp and longjmp built in that mode.
get_property(setjmp_branch_protection_modes
  GLOBAL PROPERTY setjmp_branch_protection_modes)
foreach(mode IN LISTS setjmp_branch_protection_modes)
  string(MAKE_C_IDENTIFIER ${mode} mode_name)
  add_libc_test(
    setjmp_branch_protection_${mode_name}_test
    SUITE
      libc-setjmp-tests
    SRCS
      setjmp_test.cpp
    CXX_STANDARD
      20
    COMPILE_OPTIONS
      -mbranch-protection=${mode}
    DEPENDS
      libc.hdr.limits_macros
      libc.src.__support.macros.attributes
      libc.src.__support.macros.properties.architectures
      libc.src.setjmp.aarch64.longjmp_branch_protection_${mode_name}
      libc.src.setjmp.aarch64.setjmp_branch_protection_${mode_name}
  )
endforeach()

add_libc_test(
  sigsetjmp_test
  SUITE
    libc-setjmp-tests
  SRCS
    sigsetjmp_test.cpp
  CXX_STANDARD
    20
  DEPENDS
    libc.src.setjmp.sigsetjmp
    libc.src.setjmp.siglongjmp
    libc.src.signal.sigprocmask
    libc.src.string.memset
    libc.src.string.memcmp
    libc.hdr.types.sigset_t
)
