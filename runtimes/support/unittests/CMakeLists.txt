add_custom_target(RuntimesSupportUnitTests)
set_target_properties(RuntimesSupportUnitTests PROPERTIES
  FOLDER "Runtimes/Tests")

# add_unittest() links LLVMSupport, which a runtimes build may not have.
add_executable(RuntimesSupportTests EXCLUDE_FROM_ALL
  CustomizationTest.cpp
  SmallVectorTest.cpp
  StringRefTest.cpp
)
set_target_properties(RuntimesSupportTests PROPERTIES
  FOLDER "Runtimes/Tests"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(RuntimesSupportTests PRIVATE
  llvm-runtimes-support default_gtest_main default_gtest)
add_dependencies(RuntimesSupportUnitTests RuntimesSupportTests)

configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

add_lit_testsuite(check-runtimes-support
  "Running runtimes support unit tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS RuntimesSupportUnitTests
)
