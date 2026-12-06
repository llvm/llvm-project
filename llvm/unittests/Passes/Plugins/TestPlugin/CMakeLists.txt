add_llvm_library(TestPlugin MODULE BUILDTREE_ONLY
    TestPlugin.cpp

    DEPENDS
    analysis_gen
    intrinsics_gen
    )

# Put PLUGIN next to the unit test executable.
set_output_directory(TestPlugin
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_CFG_INTDIR}/../
    LIBRARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_CFG_INTDIR}/../
    )
set_target_properties(TestPlugin PROPERTIES FOLDER "Tests")

add_dependencies(PluginsTests TestPlugin)
