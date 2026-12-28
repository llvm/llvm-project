include_guard()

# --- Bedrock Library Type: SHARED / STATIC ---
set(orc_rt_bedrock_library_types SHARED STATIC)
set(ORC_RT_BEDROCK_LIBRARY_TYPE "STATIC" CACHE STRING
  "Build Bedrock as SHARED or STATIC")
set_property(CACHE ORC_RT_BEDROCK_LIBRARY_TYPE PROPERTY STRINGS
  ${orc_rt_bedrock_library_types})
string(TOUPPER "${ORC_RT_BEDROCK_LIBRARY_TYPE}" ORC_RT_BEDROCK_LIBRARY_TYPE)
if(NOT ORC_RT_BEDROCK_LIBRARY_TYPE IN_LIST orc_rt_bedrock_library_types)
  message(FATAL_ERROR "ORC_RT_BEDROCK_LIBRARY_TYPE must be one of: "
      "${orc_rt_bedrock_library_types}")
endif()
if(ORC_RT_BEDROCK_LIBRARY_TYPE STREQUAL "SHARED" AND NOT ORC_RT_ENABLE_PIC)
  message(WARNING
    "ORC_RT_BEDROCK_LIBRARY_TYPE is SHARED, but ORC_RT_ENABLE_PIC is OFF.")
endif()
