# Verifies that all global symbols in INPUT are listed in EXPECTED.

# Scripts do not inherit policies, and IN_LIST needs CMP0057.
cmake_minimum_required(VERSION 3.31.0)

execute_process(
  COMMAND "${NM}" -f posix -g "${INPUT}"
  RESULT_VARIABLE nm_result
  OUTPUT_VARIABLE nm_output
  ERROR_VARIABLE nm_error
)
if(NOT nm_result EQUAL 0)
  message(FATAL_ERROR "${NM} failed (${nm_result}): ${nm_error}")
endif()

file(STRINGS "${EXPECTED}" expected_lines)
set(expected_symbols "")
foreach(line IN LISTS expected_lines)
  if(NOT line STREQUAL "" AND NOT line MATCHES "^#")
    list(APPEND expected_symbols "${line}")
  endif()
endforeach()

string(REGEX REPLACE "\r?\n" ";" nm_lines "${nm_output}")
set(unexpected_symbols "")
set(found_symbols FALSE)
foreach(line IN LISTS nm_lines)
  if(line MATCHES "^([^ ]+ [^ ])")
    set(found_symbols TRUE)
    set(sym "${CMAKE_MATCH_1}")
    if(NOT sym IN_LIST expected_symbols)
      list(APPEND unexpected_symbols "${sym}")
    endif()
  endif()
endforeach()

if(NOT found_symbols)
  message(FATAL_ERROR "Failed: no global symbols found in ${INPUT}")
endif()

if(unexpected_symbols)
  list(REMOVE_DUPLICATES unexpected_symbols)
  list(SORT unexpected_symbols)
  string(JOIN "\n" unexpected_str ${unexpected_symbols})
  message(FATAL_ERROR "Failed: unexpected symbols in ${INPUT}:\n${unexpected_str}")
endif()
