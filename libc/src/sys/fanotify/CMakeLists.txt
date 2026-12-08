if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/${LIBC_TARGET_OS})
endif()

add_entrypoint_object(
  fanotify_init
  ALIAS
  DEPENDS
    .${LIBC_TARGET_OS}.fanotify_init
)

