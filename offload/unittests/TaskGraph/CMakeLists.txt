# The taskgraph's construction and lane lowering are pure graph code, so the
# lowering is compiled straight into the test rather than linked from
# libomptarget: no device and no runtime.
set(LLVM_LINK_COMPONENTS Support)

add_unittest(OffloadUnitTests "TaskGraph.unittests"
  TaskGraphBuilderTest.cpp
  TaskGraphScheduleTest.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../libomptarget/src/TaskGraphSchedule.cpp
)

# The graph's types name the offload API's, whose header is generated.
add_dependencies(TaskGraph.unittests OffloadAPI)

target_include_directories(TaskGraph.unittests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../libomptarget/include
  ${LIBOMPACCSUPPORT_INCLUDE_DIR}
  ${LIBOMPTARGET_INCLUDE_DIR}
  $<TARGET_PROPERTY:LLVMOffloadObjects,INTERFACE_INCLUDE_DIRECTORIES>
)
