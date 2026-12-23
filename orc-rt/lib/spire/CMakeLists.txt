# SPIRE has no host-specific sources: sys/posix/ names the interface family
# (dlfcn.h), and its implementation is built for every target.
set(ORC_RT_SPIRE_SOURCES
  sys/posix/dlfcn-jit.cpp
  )

add_library(orc-rt-spire-objects OBJECT ${ORC_RT_SPIRE_SOURCES})

set_target_properties(orc-rt-spire-objects PROPERTIES
  POSITION_INDEPENDENT_CODE ${ORC_RT_ENABLE_PIC}
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)

target_link_libraries(orc-rt-spire-objects PUBLIC orc-rt-headers)

# Apply RTTI and exceptions compile flags
target_compile_options(orc-rt-spire-objects PRIVATE ${ORC_RT_COMPILE_FLAGS})

# The shipped library: SPIRE's objects plus Support's (Support is never
# shipped on its own).
add_library(orc-rt-spire STATIC)

target_link_libraries(orc-rt-spire PUBLIC orc-rt-headers)

target_link_libraries(orc-rt-spire
  PRIVATE $<BUILD_INTERFACE:orc-rt-spire-objects>
          $<BUILD_INTERFACE:orc-rt-support-objects>)

# TODO: Use common runtimes infrastructure for output and install paths
install(TARGETS orc-rt-spire
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          COMPONENT OrcRT_Development
)
