# These tests exercise device-independent runtime helpers on the host. They do
# not need an offload plugin, device binary, GPU, or host OpenMP runtime.
if(CMAKE_CROSSCOMPILING)
  message(WARNING "OpenMP device unittests disabled because we are cross-compiling")
  return()
endif()

# Make the targets default_gtest and default_gtest_main available.
if ("openmp" IN_LIST LLVM_ENABLE_PROJECTS)
  # llvm_gtest should already exist
else ()
  # LLVM_ENABLE_RUNTIMES build
  build_gtest()
endif ()

add_custom_target(OpenMPDeviceUnitTests)
set_target_properties(OpenMPDeviceUnitTests PROPERTIES FOLDER "OpenMP/Tests")

add_unittest(OpenMPDeviceUnitTests WorkshareTests WorkshareTest.cpp)
target_include_directories(WorkshareTests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../include)

# Trap on signed overflow without requiring a sanitizer runtime.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(
  "-fsanitize=signed-integer-overflow -fsanitize-trap=signed-integer-overflow"
  OPENMP_DEVICE_UNITTESTS_HAVE_SANITIZE_TRAP)
if(OPENMP_DEVICE_UNITTESTS_HAVE_SANITIZE_TRAP)
  target_compile_options(WorkshareTests PRIVATE
    -fsanitize=signed-integer-overflow
    -fsanitize-trap=signed-integer-overflow)
endif()

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

add_openmp_testsuite(
  check-openmp-device-unit
  "Running OpenMP device unit tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS OpenMPDeviceUnitTests
)
