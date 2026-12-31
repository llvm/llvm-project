# Initial cache of the i686-pc-windows-msvc runtimes build of the x64 release
# packages; stage2-cache.cmake passes it with RUNTIMES_<target>_CACHE_FILES.

# The build runs in an x64 developer environment, whose LIB lists only x64
# libraries. Put their x86 counterparts first on every link line, so that the
# configure checks and the sanitizer DLLs link against the 32-bit CRT and SDK.
file(TO_CMAKE_PATH "$ENV{LIB}" i686_lib_dirs)
set(i686_linker_flags "/machine:X86")
set(i686_found_libpath OFF)
foreach(dir IN LISTS i686_lib_dirs)
  if(dir MATCHES "^(.*)/x64/*$")
    set(x86_dir "${CMAKE_MATCH_1}/x86")
    if(IS_DIRECTORY "${x86_dir}")
      string(APPEND i686_linker_flags " \"-libpath:${x86_dir}\"")
      set(i686_found_libpath ON)
    endif()
  endif()
endforeach()
if(NOT i686_found_libpath)
  message(FATAL_ERROR "No x86 library directory found next to the x64 ones in "
                      "LIB ($ENV{LIB}). Run the build from a Visual Studio "
                      "developer environment that has the x86 libraries installed.")
endif()
# Setting these replaces CMake's default /machine:X86, so keep it.
foreach(kind EXE SHARED MODULE)
  set(CMAKE_${kind}_LINKER_FLAGS "${i686_linker_flags}" CACHE STRING "" FORCE)
endforeach()

# Build the same components as the x64 runtimes, but none of their tests: the
# release checks run the x64 tests only.
set(COMPILER_RT_BUILD_ORC "OFF" CACHE BOOL "" FORCE)
set(COMPILER_RT_INCLUDE_TESTS "OFF" CACHE BOOL "" FORCE)
