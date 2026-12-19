if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
endif()

add_entrypoint_object(
  gnu_dev_makedev
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.gnu_dev_makedev
)

add_entrypoint_object(
  gnu_dev_major
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.gnu_dev_major
)

add_entrypoint_object(
  gnu_dev_minor
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.gnu_dev_minor
)
