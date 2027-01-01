include(OrcRTTesting)

# Inputs shared by the unit and regression tests.
add_subdirectory(Inputs)

if (ORC_RT_LLVM_TOOLS_AVAILABLE AND COMMAND configure_lit_site_cfg AND COMMAND add_lit_testsuite)
  configure_lit_site_cfg(
    ${CMAKE_CURRENT_SOURCE_DIR}/regression/lit.site.cfg.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/regression/lit.site.cfg.py
    MAIN_CONFIG
    ${CMAKE_CURRENT_SOURCE_DIR}/regression/lit.cfg.py
  )

  # Build the regression test-support tools.
  add_subdirectory(tools)

  list(APPEND ORC_RT_TEST_DEPS
    ogre
    orc-rt-log-check
    orc-rt-process-info-check
    orc-rt-smoke-check
    orc-rt-test-dylib
  )

  add_custom_target(orc-rt-test-depends DEPENDS ${ORC_RT_TEST_DEPS})
  set_target_properties(orc-rt-test-depends PROPERTIES FOLDER "orc-rt/Tests")

  add_lit_testsuite(check-orc-rt "Running the ORC-RT regression tests"
    ${CMAKE_CURRENT_BINARY_DIR}/regression
    DEPENDS ${ORC_RT_TEST_DEPS}
    )
else()
  message(STATUS "ORC-RT regression tests disabled (LLVM lit/testing tools unavailable).")
endif()

# Build and register the unit test suite.
add_subdirectory(unit)

if (COMMAND configure_lit_site_cfg AND COMMAND add_lit_testsuite)
  configure_lit_site_cfg(
    ${CMAKE_CURRENT_SOURCE_DIR}/unit/lit.site.cfg.py.in
    ${CMAKE_CURRENT_BINARY_DIR}/unit/lit.site.cfg.py
    MAIN_CONFIG
    ${CMAKE_CURRENT_SOURCE_DIR}/unit/lit.cfg.py
    )

  # add_lit_testsuites(ORC-RT ${CMAKE_CURRENT_SOURCE_DIR}
  #   DEPENDS ${ORC_RT_TEST_DEPS}
  # )

  add_lit_testsuite(check-orc-rt-unit "Running orc-rt unittest suites"
    ${CMAKE_CURRENT_BINARY_DIR}/unit
    EXCLUDE_FROM_CHECK_ALL
    DEPENDS OrcRTUnitTests)
else()
  add_custom_target(check-orc-rt-unit
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure
    WORKING_DIRECTORY ${ORC_RT_BINARY_DIR}
    DEPENDS OrcRTUnitTests
    COMMENT "Running orc-rt unittest suites"
    USES_TERMINAL)
endif()
