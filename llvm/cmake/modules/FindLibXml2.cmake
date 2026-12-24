# Try to find the libxml2 library
#
# If successful, the following variables will be defined:
# LIBXML2_INCLUDE_DIR
# LIBXML2_LIBRARY
# LIBXML2_STATIC_LIBRARY
# LibXml2_FOUND
#
# Additionally, the following import targets will be defined:
# LibXml2::LibXml2
# LibXml2::LibXml2Static (if the static library is found)

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(PC_LIBXML QUIET libxml-2.0)
endif()

find_path(LIBXML2_INCLUDE_DIR NAMES libxml/xpath.h
  HINTS
  ${PC_LIBXML_INCLUDEDIR}
  ${PC_LIBXML_INCLUDE_DIRS}
  PATH_SUFFIXES libxml2
)

if(DEFINED LIBXML2_LIBRARIES AND NOT DEFINED LIBXML2_LIBRARY)
  set(LIBXML2_LIBRARY "${LIBXML2_LIBRARIES}" CACHE FILEPATH "Path to libxml2 library")
endif()

find_library(LIBXML2_LIBRARY NAMES xml2 libxml2 libxml2s libxml2_a
  HINTS
  ${PC_LIBXML_LIBDIR}
  ${PC_LIBXML_LIBRARY_DIRS}
)

find_library(LIBXML2_STATIC_LIBRARY NAMES
  "${CMAKE_STATIC_LIBRARY_PREFIX}libxml2s${CMAKE_STATIC_LIBRARY_SUFFIX}"
  "${CMAKE_STATIC_LIBRARY_PREFIX}xml2${CMAKE_STATIC_LIBRARY_SUFFIX}"
  "${CMAKE_STATIC_LIBRARY_PREFIX}libxml2${CMAKE_STATIC_LIBRARY_SUFFIX}"
  HINTS
  ${PC_LIBXML_LIBDIR}
  ${PC_LIBXML_LIBRARY_DIRS}
)

# On Windows, the LibXml2 libraries installed by the vcpkg tool have the identical
# file names for the static and dynamic revisions. Try to figure out which one we got
# by examining the library for references to the appropriate .dll file.
if(MSVC AND LIBXML2_LIBRARY)
  # CMAKE_AR automatically resolves to lib.exe (or llvm-lib.exe) on MSVC
  execute_process(
    COMMAND "${CMAKE_AR}" /nologo /list "${LIBXML2_LIBRARY}"
    OUTPUT_VARIABLE _LIB_LIST_OUTPUT
    RESULT_VARIABLE _LIB_LIST_RESULT
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  if(_LIB_LIST_RESULT EQUAL 0
     AND _LIB_LIST_OUTPUT MATCHES "libxml2\\.dll")
      set(LIBXML2_IS_SHARED TRUE)
  endif()
endif()

include(FindPackageHandleStandardArgs)

# When pkg-config is unavailable or has no .pc file for libxml2 (e.g. when
# linking against a static libxml2-pic.a that ships no libxml-2.0.pc),
# PC_LIBXML_VERSION is left empty.  Fall back to reading the version from the
# xmlversion.h header so that the >=2.8 version check in
# find_package_handle_standard_args succeeds.
if(NOT PC_LIBXML_VERSION AND LIBXML2_INCLUDE_DIR AND
   EXISTS "${LIBXML2_INCLUDE_DIR}/libxml/xmlversion.h")
  file(STRINGS "${LIBXML2_INCLUDE_DIR}/libxml/xmlversion.h"
       _libxml2_version_str REGEX "^#define[\t ]+LIBXML_DOTTED_VERSION[\t ]+\".*\"")
  if(_libxml2_version_str)
    string(REGEX REPLACE "^#define[\t ]+LIBXML_DOTTED_VERSION[\t ]+\"([^\"]*)\".*" "\\1"
           PC_LIBXML_VERSION "${_libxml2_version_str}")
  if(LIBXML2_IS_SHARED)
    set(PC_LIBXML_VERSION "${PC_LIBXML_VERSION} (dll)")
  endif()
  endif()
  unset(_libxml2_version_str)
endif()

# Only take pkg-config's flags if it describes the library we found; otherwise
# keep any user-provided LIBXML2_DEFINITIONS, like CMake's own module does.
unset(LIBXML2_DEFINITIONS)
foreach(libxml2_pc_lib_dir IN LISTS PC_LIBXML_LIBDIR PC_LIBXML_LIBRARY_DIRS)
  if(LIBXML2_LIBRARY MATCHES "^${libxml2_pc_lib_dir}")
    set(LIBXML2_DEFINITIONS ${PC_LIBXML_CFLAGS_OTHER})
    break()
  endif()
endforeach()

find_package_handle_standard_args(LibXml2
  REQUIRED_VARS LIBXML2_LIBRARY LIBXML2_INCLUDE_DIR
  VERSION_VAR PC_LIBXML_VERSION
)

if(LibXml2_FOUND)
  # Static libraries need their transitive dependencies for linking.
  set(LIBXML2_STATIC_DEPS)
  foreach(lib IN LISTS PC_LIBXML_STATIC_LIBRARIES)
    if(NOT lib STREQUAL "xml2")
      list(APPEND LIBXML2_STATIC_DEPS ${lib})
    endif()
  endforeach()

  if(NOT TARGET LibXml2::LibXml2)
    add_library(LibXml2::LibXml2 UNKNOWN IMPORTED)
    set_target_properties(LibXml2::LibXml2 PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${LIBXML2_INCLUDE_DIR}"
        INTERFACE_COMPILE_OPTIONS "${LIBXML2_DEFINITIONS}"
        IMPORTED_LOCATION "${LIBXML2_LIBRARY}")
    # A prefix containing only a static libxml2 also supplies the default target.
    if(LIBXML2_LIBRARY STREQUAL LIBXML2_STATIC_LIBRARY
       AND NOT LIBXML2_IS_SHARED)
       if(LIBXML2_STATIC_DEPS)
         set_property(TARGET LibXml2::LibXml2 APPEND PROPERTY
           INTERFACE_LINK_LIBRARIES "${LIBXML2_STATIC_DEPS}")
       endif()
       set_property(TARGET LibXml2::LibXml2 APPEND PROPERTY
           INTERFACE_COMPILE_DEFINITIONS LIBXML_STATIC)
       if(WIN32)
         # On Windows, static libxml2 requires bcrypt.lib.
         set_property(TARGET LibXml2::LibXml2 APPEND PROPERTY
             INTERFACE_LINK_LIBRARIES "$<LINK_ONLY:bcrypt>")
       endif()
    endif()
  endif()
  if(LIBXML2_STATIC_LIBRARY AND NOT LIBXML2_IS_SHARED
     AND NOT TARGET LibXml2::LibXml2Static)
    add_library(LibXml2::LibXml2Static STATIC IMPORTED)
    set_target_properties(LibXml2::LibXml2Static PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${LIBXML2_INCLUDE_DIR}"
        INTERFACE_COMPILE_OPTIONS "${LIBXML2_DEFINITIONS}"
        INTERFACE_COMPILE_DEFINITIONS LIBXML_STATIC
        IMPORTED_LOCATION "${LIBXML2_STATIC_LIBRARY}")
    if(LIBXML2_STATIC_DEPS)
      set_target_properties(LibXml2::LibXml2Static PROPERTIES
          INTERFACE_LINK_LIBRARIES "${LIBXML2_STATIC_DEPS}")
    endif()
    if(WIN32)
        # On Windows, static libxml2 requires bcrypt.lib.
        set_property(TARGET LibXml2::LibXml2Static APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES "$<LINK_ONLY:bcrypt>")
    endif()
  endif()
endif()

set(LIBXML2_INCLUDE_DIRS ${LIBXML2_INCLUDE_DIR})
set(LIBXML2_LIBRARIES ${LIBXML2_LIBRARY})

mark_as_advanced(LIBXML2_INCLUDE_DIR LIBXML2_LIBRARY LIBXML2_STATIC_LIBRARY)
