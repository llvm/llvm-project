include(OrcRTBedrock)

# Shared defaults for all runtime library targets under lib/.
set(CMAKE_POSITION_INDEPENDENT_CODE ${ORC_RT_ENABLE_PIC})
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# Support must be configured first: Bedrock embeds its objects.
add_subdirectory(support)
add_subdirectory(bedrock)

# Each connect library builds on the ones listed before it.
add_subdirectory(connect)
add_subdirectory(connect-socket)
add_subdirectory(connect-tcp)
