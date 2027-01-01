# Building orc-rt

## Getting Started

The basic steps needed to build orc-rt are:

* Checkout llvm-project:

   * ``cd where-you-want-llvm-to-live``
   * ``git clone https://github.com/llvm/llvm-project.git``

* Configure and build orc-rt:

   CMake is the only supported configuration system.

   Clang is the preferred compiler when building and using orc-rt.

   * ``cd where you want to build llvm``
   * ``mkdir build``
   * ``cd build``
   * ``cmake -G <generator> -DLLVM_ENABLE_RUNTIMES=orc-rt [options] <llvm-monorepo>/runtimes``

   For more information about configuring orc-rt see :ref:`CMake Options`.

   * ``make orc-rt`` --- will build orc-rt.
   * ``make check-orc-rt`` --- will run the test suite.

   Shared and static libraries for orc-rt should now be present in
   llvm/build/lib.

* **Optional**: Install orc-rt

   Remember to use the CMake option ``CMAKE_INSTALL_PREFIX`` to select a safe
   place to install orc-rt.

   * ``make install-orc-rt`` --- Will install the libraries and the headers

## Standalone build (without LLVM)

``orc-rt`` can also be configured directly without the ``runtimes/`` wrapper
or an LLVM build:

* ``cmake -G Ninja -S <llvm-monorepo>/orc-rt -B build``
* ``ninja -C build`` --- builds the runtime libraries, ``ogre``, and unit tests
* ``ninja -C build check-orc-rt-unit`` --- runs the unit tests via CTest
* ``ninja -C build check-orc-rt`` --- runs the regression tests via ``lit``

In standalone mode, unit tests build GTest from ``ORC_RT_GTEST_SOURCE_DIR``
(defaulting to ``../third-party/unittest`` when present) or locate an external
installation via ``find_package(GTest)`` when ``ORC_RT_USE_EXTERNAL_GTEST=ON``
(or when ``../third-party/unittest`` is absent).

Regression tests resolve each tool in ``ORC_RT_LLVM_TOOLS`` as a CMake
executable target: reusing in-tree LLVM targets when present, otherwise
creating an ``IMPORTED`` target from ``ORC_RT_LLVM_TOOLS_DIR``, ``$PATH``, or
standard prefixes (``/opt/homebrew/opt/llvm/bin``,
``/usr/local/opt/llvm/bin``). When any tools in ``ORC_RT_LLVM_TOOLS`` are
missing in a standalone build and ``../llvm`` is present, CMake registers one
on-demand ``orc-rt-llvm-tools`` target (excluded from the default build) that
builds only the missing tools when ``check-orc-rt`` or ``orc-rt-llvm-tools``
is invoked.

## CMake Options

Here are some of the CMake variables that are used often, along with a
brief explanation and LLVM-specific notes. For full documentation, check the
CMake docs or execute ``cmake --help-variable VARIABLE_NAME``.

**CMAKE_BUILD_TYPE**:STRING
  Sets the build type for ``make`` based generators. Possible values are
  Release, Debug, RelWithDebInfo and MinSizeRel. On systems like Visual Studio
  the user sets the build type with the IDE settings.

**CMAKE_INSTALL_PREFIX**:PATH
  Path where LLVM will be installed if "make install" is invoked or the
  "INSTALL" target is built.

**CMAKE_CXX_COMPILER**:STRING
  The C++ compiler to use when building and testing orc-rt.

**RUNTIMES_GTEST_SOURCE_DIR**:PATH
  GTest and GMock sources that the unit tests build for the runtime's target,
  laid out as LLVM's ``third-party/unittest``, which is the default. The unit
  tests need no GTest from the LLVM build, and the other runtimes share the
  setting.

**RUNTIMES_USE_EXTERNAL_GTEST**:BOOL
  When ``ON``, locate a pre-installed GTest/GMock via ``find_package(GTest)``
  (controlled by ``GTest_DIR`` or ``CMAKE_PREFIX_PATH``) instead of building
  from ``RUNTIMES_GTEST_SOURCE_DIR``.

## orc-rt specific options

* option:: ORC_RT_ENABLE_ASSERTIONS:BOOL

  **Default**: ``ON``

  Toggle assertions independent of the build mode.

* option:: ORC_RT_ENABLE_PEDANTIC:BOOL

  **Default**: ``ON``

  Compile with -Wpedantic.

* option:: ORC_RT_ENABLE_WERROR:BOOL

  **Default**: ``ON``

  Compile with -Werror

* option:: ORC_RT_LLVM_TOOLS_DIR:PATH

  Directory containing pre-installed LLVM testing tools (``FileCheck``,
  ``not``, ``split-file``, and optional ``llvm-jitlink``/``llvm-mc``/``clang``).
  Overrides automatic discovery in standalone builds and ``${LLVM_BINARY_DIR}/bin``
  in LLVM/``runtimes`` builds.

* option:: ORC_RT_LLVM_TOOLS:STRING

  **Default**: ``FileCheck;not;split-file;llvm-jitlink;llvm-mc``

  Semicolon-separated list of LLVM tools resolved as CMake targets (and built
  on demand by the standalone ``orc-rt-llvm-tools`` fallback when missing).
  Only missing tools are built; when neither ``llvm-jitlink`` nor ``llvm-mc``
  is missing, the fallback configures with ``LLVM_TARGETS_TO_BUILD=""`` (zero
  codegen targets).
