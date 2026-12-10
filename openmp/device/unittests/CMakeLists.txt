# These tests exercise device-independent runtime helpers on the host. They do
# not need an offload plugin, device binary, GPU, or host OpenMP runtime.
if(CMAKE_CROSSCOMPILING)
  message(STATUS "OpenMP device unittests disabled because we are cross-compiling")
  return()
endif()

if(NOT TARGET llvm_gtest AND NOT TARGET default_gtest)
  message(STATUS "OpenMP device unittests disabled because GTest is unavailable")
  return()
endif()

add_custom_target(OpenMPDeviceUnitTests)
set_target_properties(OpenMPDeviceUnitTests PROPERTIES FOLDER "OpenMP/Tests")

add_unittest(OpenMPDeviceUnitTests WorkshareTests WorkshareTest.cpp)
target_include_directories(WorkshareTests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../include)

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
