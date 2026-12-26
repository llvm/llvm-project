# Static settings for the stage 2 self-hosted compiler and the packages
# produced from it. The driver passes this file to CMake after the generated
# cache, so the assignments here override the shared release flags.
# Machine-specific paths and PGO flags stay in the PowerShell driver.

set(LLVM_ENABLE_PROJECTS "clang;clang-tools-extra;lld;lldb;flang;mlir" CACHE STRING "" FORCE)
set(LLVM_ENABLE_RUNTIMES "compiler-rt;openmp" CACHE STRING "" FORCE)
set(LLDB_RELOCATABLE_PYTHON "1" CACHE STRING "" FORCE)
set(LLDB_EMBED_PYTHON_HOME "OFF" CACHE STRING "" FORCE)

# x64 packages also carry the 32-bit x86 compiler-rt libraries (sanitizers,
# fuzzer, profile, builtins), so that clang can build and link instrumented
# programs for i686-pc-windows-msvc. Build.ps1 sets
# LLVM_RELEASE_ENABLE_I686_RUNTIMES for x64 builds only.
if(LLVM_RELEASE_ENABLE_I686_RUNTIMES)
  set(i686_target "i686-pc-windows-msvc")
  set(LLVM_RUNTIME_TARGETS "default;${i686_target}" CACHE STRING "" FORCE)
  # A compiler-rt runtimes target also builds the builtins for that target.
  # Keep them next to the x64 libraries, as
  # lib/clang/<version>/lib/windows/clang_rt.<name>-i386.lib.
  set(BUILTINS_${i686_target}_LLVM_ENABLE_PER_TARGET_RUNTIME_DIR "OFF" CACHE BOOL "" FORCE)
  set(RUNTIMES_${i686_target}_LLVM_ENABLE_RUNTIMES "compiler-rt" CACHE STRING "" FORCE)
  # The build environment lists only x64 libraries; this cache adds the x86
  # ones to the i686 link lines and turns off the i686 tests.
  set(RUNTIMES_${i686_target}_CACHE_FILES
      "${CMAKE_CURRENT_LIST_DIR}/i686-runtimes-cache.cmake" CACHE STRING "" FORCE)
endif()
