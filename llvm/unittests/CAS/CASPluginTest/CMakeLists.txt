if (NOT LLVM_ENABLE_ONDISK_CAS OR NOT LLVM_ENABLE_PIC)
  return()
endif()

set(LLVM_LINK_COMPONENTS
  CAS
  Support
  )

set(LLVM_EXPORTED_SYMBOL_FILE ${CMAKE_CURRENT_SOURCE_DIR}/CASPluginTest.exports)

add_llvm_library(CASPluginTest SHARED BUILDTREE_ONLY
  CASPluginTest.cpp

  LINK_LIBS ${LLVM_PTHREAD_LIB}
  )

# A variant of the plugin that doesn't export the optional validation and
# recovery functions, for testing clients against plugins that lack them.
file(STRINGS CASPluginTest.exports NO_VALIDATION_EXPORTS)
list(FILTER NO_VALIDATION_EXPORTS EXCLUDE REGEX "validate|recover")
list(JOIN NO_VALIDATION_EXPORTS "\n" NO_VALIDATION_EXPORTS)
set(LLVM_EXPORTED_SYMBOL_FILE
  ${CMAKE_CURRENT_BINARY_DIR}/CASPluginTestNoValidation.symbols)
file(CONFIGURE OUTPUT ${LLVM_EXPORTED_SYMBOL_FILE}
  CONTENT "${NO_VALIDATION_EXPORTS}\n")

add_llvm_library(CASPluginTestNoValidation SHARED BUILDTREE_ONLY
  CASPluginTest.cpp

  LINK_LIBS ${LLVM_PTHREAD_LIB}
  )

# Leave the exported symbols to the export file, rather than dllexport.
target_compile_definitions(CASPluginTestNoValidation PRIVATE LLCAS_PUBLIC=)

foreach(target CASPluginTest CASPluginTestNoValidation)
  set_target_properties(${target} PROPERTIES
    PREFIX ""
    SUFFIX ${LLVM_PLUGIN_EXT}
    FOLDER "Tests"
    )
  set_property(TARGET ${target} PROPERTY VERSION)
  set_property(TARGET ${target} PROPERTY SOVERSION)
endforeach()
