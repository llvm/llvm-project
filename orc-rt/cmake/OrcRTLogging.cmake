include_guard()

# User-settable options (everything below them is validation and derivation):
#   ORC_RT_LOG_BACKEND  none (default) | printf | os_log
#   ORC_RT_LOG_LEVEL    error | warning | info (default) | debug

block(SCOPE_FOR VARIABLES PROPAGATE
  ORC_RT_LOG_LEVEL_VALUE
  ORC_RT_LOG_BACKEND_VALUE
)
  set(default_level "info")
  set(valid_levels error warning info debug)
  list(JOIN valid_levels ", " valid_levels_str)
  set(ORC_RT_LOG_LEVEL "${default_level}" CACHE STRING
    "Lowest log level compiled in (${valid_levels_str})")
  set_property(CACHE ORC_RT_LOG_LEVEL PROPERTY STRINGS ${valid_levels})

  set(valid_backends none printf os_log)
  list(JOIN valid_backends ", " valid_backends_str)
  set(ORC_RT_LOG_BACKEND "none" CACHE STRING
    "ORC-RT logging backend (${valid_backends_str})")
  set_property(CACHE ORC_RT_LOG_BACKEND PROPERTY STRINGS ${valid_backends})

  # Validate the level and derive its config.h macro symbol.
  if(NOT ORC_RT_LOG_LEVEL IN_LIST valid_levels)
    message(FATAL_ERROR
      "ORC_RT_LOG_LEVEL must be one of: ${valid_levels_str} "
      "(got '${ORC_RT_LOG_LEVEL}')")
  endif()
  string(TOUPPER "ORC_RT_LOG_LEVEL_${ORC_RT_LOG_LEVEL}" ORC_RT_LOG_LEVEL_VALUE)

  # Validate the backend (os_log is Apple-only) and derive its config.h macro symbol.
  if(NOT ORC_RT_LOG_BACKEND IN_LIST valid_backends)
    message(FATAL_ERROR
      "ORC_RT_LOG_BACKEND must be one of: ${valid_backends_str} "
      "(got '${ORC_RT_LOG_BACKEND}')")
  endif()
  if(ORC_RT_LOG_BACKEND STREQUAL "os_log" AND NOT APPLE)
    message(FATAL_ERROR
      "ORC_RT_LOG_BACKEND=os_log is only supported on Apple platforms.")
  endif()
  string(TOUPPER "ORC_RT_LOG_BACKEND_${ORC_RT_LOG_BACKEND}" ORC_RT_LOG_BACKEND_VALUE)

  # The "none" backend compiles all logging out, so the level has no effect. Warn
  # if the user picked a non-default level under it, as their choice is ignored.
  if(ORC_RT_LOG_BACKEND STREQUAL "none" AND
     NOT ORC_RT_LOG_LEVEL STREQUAL "${default_level}")
    message(WARNING
      "ORC_RT_LOG_LEVEL is set to '${ORC_RT_LOG_LEVEL}', but ORC_RT_LOG_BACKEND is "
      "'none', so no logging is compiled in and the level has no effect. Select a "
      "backend (printf or os_log) to enable logging.")
  endif()
endblock()
