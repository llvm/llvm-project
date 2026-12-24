@echo off

REM Filter out tests that are known to fail.
set "LIT_FILTER_OUT=gh110231.cpp|crt_initializers.cpp|init-order-atexit.cpp|use_after_return_linkage.cpp|initialization-bug.cpp|initialization-bug-no-global.cpp|trace-malloc-unbalanced.test|trace-malloc-2.test|TraceMallocTest|TestLockFileExclusive"

setlocal enabledelayedexpansion
goto begin

:usage
echo Script for building the LLVM installer on Windows,
echo used for the releases at https://github.com/llvm/llvm-project/releases
echo.
echo Usage: build_llvm_release.bat --version ^<version^> [--x86,--x64, --arm64] [--skip-checkout] [--local-python] [--force-msvc] [--fast-build]
echo.
echo Options:
echo --version: [required] version to build
echo --help: display this help
echo --x86: build and test x86 variant
echo --x64: build and test x64 variant
echo --arm64: build and test arm64 variant
echo --skip-checkout: use local git checkout instead of downloading src.zip
echo --local-python: use installed Python and does not try to use a specific version (3.11)
echo --force-msvc: use MSVC compiler for stage0, even if clang-cl is present
echo.
echo Note: At least one variant to build is required.
echo.
echo Example: build_llvm_release.bat --version 15.0.0 --x86 --x64
exit /b 1


:begin

::==============================================================================
:: parse args
set version=
set help=
set x86=
set x64=
set arm64=
set skip-checkout=
set local-python=
set force-msvc=
set fast-build=
call :parse_args %*

if "%help%" NEQ "" goto usage

if "%version%" == "" (
    echo --version option is required
    echo =============================
    goto usage
)

if "%arm64%" == "" if "%x64%" == "" if "%x86%" == "" (
    echo nothing to build!
    echo choose one or several variants from: --x86 --x64 --arm64
    exit /b 1
)

::==============================================================================
:: check prerequisites
REM Note:
REM   7zip versions 21.x and higher will try to extract the symlinks in
REM   llvm's git archive, which requires running as administrator.

REM Check 7-zip version and/or administrator permissions.
for /f "delims=" %%i in ('7z.exe ^| findstr /r "2[1-9].[0-9][0-9]"') do set version_7z=%%i
if not "%version_7z%"=="" (
  REM Unique temporary filename to use by the 'mklink' command.
  set "link_name=%temp%\%username%_%random%_%random%.tmp"

  REM As the 'mklink' requires elevated permissions, the symbolic link
  REM creation will fail if the script is not running as administrator.
  mklink /d "!link_name!" . 1>nul 2>nul
  if errorlevel 1 (
    echo.
    echo Script requires administrator permissions, or a 7-zip version 20.x or older.
    echo Current version is "%version_7z%"
    exit /b 1
  ) else (
    REM Remove the temporary symbolic link.
    rd "!link_name!"
  )
)

REM Prerequisites:
REM
REM   Visual Studio 2019, CMake, Ninja, GNUWin32, SWIG, Python 3,
REM   Perl (for the OpenMP run-time).
REM
REM
REM   For LLDB, SWIG version 4.1.1 should be used.
REM

:: Detect Visual Studio
set vsinstall=
set vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe

if "%VSINSTALLDIR%" NEQ "" (
  echo using enabled Visual Studio installation
  set "vsinstall=%VSINSTALLDIR%"
) else (
  echo using vswhere to detect Visual Studio installation
  FOR /F "delims=" %%r IN ('^""%vswhere%" -nologo -latest -products "*" -all -property installationPath^"') DO set vsinstall=%%r
)
set "vsdevcmd=%vsinstall%\Common7\Tools\VsDevCmd.bat"

if not exist "%vsdevcmd%" (
  echo Can't find any installation of Visual Studio
  exit /b 1
)
echo Using VS devcmd: %vsdevcmd%

::==============================================================================
:: start echoing what we do
@echo on

set python32_dir=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311-32
set python64_dir=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311
set pythonarm64_dir=C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311-arm64

set revision=llvmorg-%version%
set package_version=%version%
set build_dir=%cd%\llvm_package_%package_version%

echo Revision: %revision%
echo Package version: %package_version%
echo Build dir: %build_dir%
echo.

if exist %build_dir% (
  echo Build directory already exists: %build_dir%
  exit /b 1
)
mkdir %build_dir%
cd %build_dir% || exit /b 1

if "%skip-checkout%" == "true" (
  echo Using local source
  set llvm_src=%~dp0..\..\..
) else (
  echo Checking out %revision%
  curl -L https://github.com/llvm/llvm-project/archive/%revision%.zip -o src.zip || exit /b 1
  7z x src.zip || exit /b 1
  mv llvm-project-* llvm-project || exit /b 1
  set llvm_src=%build_dir%\llvm-project
)

set libxml_version=2.15.3
curl -O https://gitlab.gnome.org/GNOME/libxml2/-/archive/v%libxml_version%/libxml2-v%libxml_version%.tar.gz || exit /b 1
call :verify_checksum libxml2-v%libxml_version%.tar.gz sha256 0da50c1415f4ec0364569d2119b1436ba837b31df44af28569d234272c23cf1f || exit /b 1
REM 'test' directory excluded because of symlinks.
tar zxf libxml2-v%libxml_version%.tar.gz --exclude "test/*" || exit /b 1

REM FIXME: It would be preferrable to use zlib-ng here since it is better
REM        maintained and performs better than zlib, but lld tests currently
REM        assume the original zlib is used. They need to be fixed first:
REM        https://github.com/llvm/llvm-project/pull/186630#discussion_r2939953952
set zlib_version=1.3.2
curl -LO https://github.com/madler/zlib/releases/download/v%zlib_version%/zlib-%zlib_version%.tar.gz || exit /b 1
call :verify_checksum zlib-%zlib_version%.tar.gz sha256 bb329a0a2cd0274d05519d61c667c062e06990d72e125ee2dfa8de64f0119d16 || exit /b 1
tar zxf zlib-%zlib_version%.tar.gz || exit /b 1

set zstd_version=1.5.7
curl -LO https://github.com/facebook/zstd/releases/download/v%zstd_version%/zstd-%zstd_version%.tar.gz || exit /b 1
call :verify_checksum zstd-%zstd_version%.tar.gz sha256 eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3 || exit /b 1
REM 'tests' directory excluded because of symlinks.
tar zxf zstd-%zstd_version%.tar.gz --exclude "tests/*" || exit /b 1

REM Setting CMAKE_CL_SHOWINCLUDES_PREFIX to work around PR27226.
REM Have to add bcrypt.lib to the linker flags because of libxml2.
REM Common flags for all builds.
set common_compiler_flags=-DLIBXML_STATIC
set common_cmake_flags=^
  -DCMAKE_BUILD_TYPE=Release ^
  -DLLVM_ENABLE_ASSERTIONS=OFF ^
  -DLLVM_INSTALL_TOOLCHAIN_ONLY=ON ^
  -DLLVM_TARGETS_TO_BUILD="AArch64;ARM;X86;BPF;WebAssembly;RISCV;NVPTX" ^
  -DLLVM_BUILD_LLVM_C_DYLIB=ON ^
  -DPython3_FIND_REGISTRY=NEVER ^
  -DPACKAGE_VERSION=%package_version% ^
  -DCMAKE_CL_SHOWINCLUDES_PREFIX="Note: including file: " ^
  -DLLVM_ENABLE_LIBXML2=FORCE_ON ^
  -DCLANG_ENABLE_LIBXML2=OFF ^
  -DLLVM_ENABLE_ZLIB=FORCE_ON ^
  -DLLVM_ENABLE_ZSTD=FORCE_ON ^
  -DCMAKE_C_FLAGS="%common_compiler_flags%" ^
  -DCMAKE_CXX_FLAGS="%common_compiler_flags%" ^
  -DCMAKE_EXE_LINKER_FLAGS=bcrypt.lib ^
  -DCMAKE_SHARED_LINKER_FLAGS=bcrypt.lib ^
  -DLLVM_ENABLE_RPMALLOC=ON ^
  -DLLVM_ENABLE_PROJECTS="clang;lld" ^
  -DLLVM_ENABLE_RUNTIMES="compiler-rt" ^
  -DCPACK_GENERATOR="WIX" ^
  -DCOMPILER_RT_BUILD_ORC=OFF

if "%force-msvc%" == "" (
  clang-cl --version
  if !errorlevel! EQU 0 (
    lld-link --version
    if !errorlevel! EQU 0 (
      set common_compiler_flags=%common_compiler_flags% -fuse-ld=lld
      set common_cmake_flags=%common_cmake_flags%^
        -DCMAKE_C_COMPILER=clang-cl.exe ^
        -DCMAKE_CXX_COMPILER=clang-cl.exe ^
        -DCMAKE_LINKER=lld-link.exe ^
        -DLLVM_ENABLE_LLD=ON ^
        -DCMAKE_C_FLAGS="%common_compiler_flags%" ^
        -DCMAKE_CXX_FLAGS="%common_compiler_flags%"
    )
  )
)

set common_lldb_flags=^
  -DLLDB_RELOCATABLE_PYTHON=1 ^
  -DLLDB_EMBED_PYTHON_HOME=OFF

set cmake_profile_flags=""

REM Preserve original path
set OLDPATH=%PATH%

REM Build the 32-bits and/or 64-bits binaries.
if "%x86%" == "true" call :do_build_32 || exit /b 1
if "%x64%" == "true" call :do_build_64_common amd64 %python64_dir% || exit /b 1
if "%arm64%" == "true" call :do_build_64_common arm64 %pythonarm64_dir% || exit /b 1
exit /b 0

::==============================================================================
:: Build 32-bits binaries.
::==============================================================================
:do_build_32
call :set_environment %python32_dir% || exit /b 1
call "%vsdevcmd%" -arch=x86 || exit /b 1
@echo on
mkdir build32_stage0
cd build32_stage0
call :do_build_libxml || exit /b 1
call :do_build_zlib || exit /b 1
call :do_build_zstd || exit /b 1

REM Stage0 binaries directory; used in stage1.
set "stage0_bin_dir=%build_dir%/build32_stage0/bin"
set cmake_flags=^
  %common_cmake_flags% ^
  -DLLVM_ENABLE_RPMALLOC=OFF ^
  -DPython3_ROOT_DIR=%PYTHONHOME% ^
  -DLIBXML2_INCLUDE_DIR=%libxmldir%/include/libxml2 ^
  -DLIBXML2_LIBRARIES=%libxmldir%/lib/libxml2s.lib ^
  -DZLIB_INCLUDE_DIR=%zlibdir%/include ^
  -DZLIB_LIBRARY=%zlibdir%/lib/zs.lib ^
  -DZLIB_LIBRARY_RELEASE=%zlibdir%/lib/zs.lib ^
  -Dzstd_INCLUDE_DIR=%zstddir%/include ^
  -Dzstd_LIBRARY=%zstddir%/lib/zstd_static.lib

cmake -GNinja %cmake_flags% %llvm_src%\llvm || exit /b 1
ninja || exit /b 1
REM ninja check-llvm || exit /b 1
REM ninja check-clang || exit /b 1
ninja check-lld || exit /b 1
REM ninja check-runtimes || exit /b 1
cd..

REM CMake expects the paths that specifies the compiler and linker to be
REM with forward slash.
set all_cmake_flags=^
  %cmake_flags% ^
  -DLLVM_ENABLE_PROJECTS="clang;clang-tools-extra;lld;lldb;" ^
  -DLLVM_ENABLE_RUNTIMES="compiler-rt;openmp" ^
  %common_lldb_flags% ^
  %swig_cmake_flags% ^
  -DPYTHON_HOME=%PYTHONHOME% ^
  -DCMAKE_C_COMPILER=%stage0_bin_dir%/clang-cl.exe ^
  -DCMAKE_CXX_COMPILER=%stage0_bin_dir%/clang-cl.exe ^
  -DCMAKE_LINKER=%stage0_bin_dir%/lld-link.exe ^
  -DCMAKE_AR=%stage0_bin_dir%/llvm-lib.exe ^
  -DCMAKE_RC=%stage0_bin_dir%/llvm-windres.exe
set cmake_flags=%all_cmake_flags:\=/%

mkdir build32
cd build32
cmake -GNinja %cmake_flags% %llvm_src%\llvm || exit /b 1
ninja || exit /b 1
REM ninja check-llvm || exit /b 1
REM ninja check-clang || exit /b 1
ninja check-lld || exit /b 1
REM ninja check-runtimes || exit /b 1
REM ninja check-clang-tools || exit /b 1
ninja package || exit /b 1
call :verify_msi_upgrade_code || exit /b 1
cd ..

exit /b 0
::==============================================================================

::==============================================================================
:: Build 64-bits binaries (common function for both x64 and arm64)
::==============================================================================
:do_build_64_common
set arch=%1
set python_dir=%2

call :set_environment %python_dir% || exit /b 1
call "%vsdevcmd%" -arch=%arch% || exit /b 1
@echo on
mkdir build_%arch%_stage0
cd build_%arch%_stage0
call :do_build_libxml || exit /b 1
call :do_build_zlib || exit /b 1
call :do_build_zstd || exit /b 1

REM Stage0 binaries directory; used in stage1.
set "stage0_bin_dir=%build_dir%/build_%arch%_stage0/bin"
set cmake_flags=^
  %common_cmake_flags% ^
  -DPython3_ROOT_DIR=%PYTHONHOME% ^
  -DLIBXML2_INCLUDE_DIR=%libxmldir%/include/libxml2 ^
  -DLIBXML2_LIBRARIES=%libxmldir%/lib/libxml2s.lib ^
  -DZLIB_INCLUDE_DIR=%zlibdir%/include ^
  -DZLIB_LIBRARY=%zlibdir%/lib/zs.lib ^
  -DZLIB_LIBRARY_RELEASE=%zlibdir%/lib/zs.lib ^
  -Dzstd_INCLUDE_DIR=%zstddir%/include ^
  -Dzstd_LIBRARY=%zstddir%/lib/zstd_static.lib ^
  -DCLANG_DEFAULT_LINKER=lld
if "%arch%"=="arm64" (
  set cmake_flags=%cmake_flags% ^
    -DCOMPILER_RT_BUILD_SANITIZERS=OFF
)

cmake -GNinja %cmake_flags% ^
  -DLLVM_TARGETS_TO_BUILD=Native ^
  %llvm_src%\llvm || exit /b 1
ninja clang lld llvm-lib llvm-windres runtimes || exit /b 1
if "%fast-build%" neq "true" (
ninja || exit /b 1
ninja check-llvm || exit /b 1
ninja check-clang || exit /b 1
ninja check-lld || exit /b 1
if "%arch%"=="amd64" (
  ninja check-runtimes || exit /b 1
)
)
cd..

REM CMake expects the paths that specifies the compiler and linker to be
REM with forward slash.
set all_cmake_flags=^
  %cmake_flags% ^
  -DCMAKE_C_COMPILER=%stage0_bin_dir%/clang-cl.exe ^
  -DCMAKE_CXX_COMPILER=%stage0_bin_dir%/clang-cl.exe ^
  -DCMAKE_LINKER=%stage0_bin_dir%/lld-link.exe ^
  -DCMAKE_AR=%stage0_bin_dir%/llvm-lib.exe ^
  -DCMAKE_RC=%stage0_bin_dir%/llvm-windres.exe
if "%arch%"=="arm64" (
  set all_cmake_flags=%all_cmake_flags% ^
    -DCPACK_SYSTEM_NAME=woa64
)
set cmake_flags=%all_cmake_flags:\=/%

mkdir build_%arch%
cd build_%arch%
if "%fast-build%" neq "true" (
  call :do_generate_profile || exit /b 1
)
cmake -GNinja %cmake_flags% ^
  -DLLVM_ENABLE_PROJECTS="clang;clang-tools-extra;lld;lldb;flang;mlir" ^
  -DLLVM_ENABLE_RUNTIMES="compiler-rt;openmp" ^
  %common_lldb_flags% ^
  %swig_cmake_flags% ^
  -DPYTHON_HOME=%PYTHONHOME% ^
  %cmake_profile_flags% %llvm_src%\llvm || exit /b 1
ninja || exit /b 1
ninja check-llvm || exit /b 1
ninja check-clang || exit /b 1
ninja check-lld || exit /b 1
if "%arch%"=="amd64" (
  ninja check-runtimes || exit /b 1
)
ninja check-clang-tools || exit /b 1
ninja check-clangd || exit /b 1
REM ninja check-flang || exit /b 1
REM ninja check-mlir || exit /b 1
REM ninja check-lldb || exit /b 1
ninja package || exit /b 1
call :verify_msi_upgrade_code || exit /b 1

:: generate tarball with install toolchain only off
if "%arch%"=="amd64" (
  set filename=clang+llvm-%version%-x86_64-pc-windows-msvc
) else (
  set filename=clang+llvm-%version%-aarch64-pc-windows-msvc
)
cmake -GNinja %cmake_flags% ^
  -DLLVM_ENABLE_PROJECTS="clang;clang-tools-extra;lld;lldb;flang;mlir" ^
  -DLLVM_ENABLE_RUNTIMES="compiler-rt;openmp" ^
  %common_lldb_flags% ^
  -DPYTHON_HOME=%PYTHONHOME% ^
  %cmake_profile_flags% ^
  -DLLVM_INSTALL_TOOLCHAIN_ONLY=OFF ^
  -DCMAKE_INSTALL_PREFIX=%build_dir%/%filename% %llvm_src%\llvm || exit /b 1
ninja install || exit /b 1
:: check llvm_config is present & returns something
%build_dir%/%filename%/bin/llvm-config.exe --bindir || exit /b 1
cd ..
7z a -ttar -so %filename%.tar %filename% | 7z a -txz -si %filename%.tar.xz

exit /b 0

::==============================================================================
:: Set PATH and some environment variables.
::==============================================================================
:set_environment
REM Restore original path
set "PATH=%OLDPATH%"

set "python_dir=%1"

REM Set Python environment
if "%local-python%" == "true" (
  set "python_dir="
  set "python_exe="
  FOR /F "delims=" %%i IN ('where python.exe') DO (
    if not defined python_exe (
      set "python_exe=%%i"
      rem Python Manager puts only the executable and a __target__ file into its bin directory.
      rem winget installs a reparse point into WindowsApps.
      rem But: CMake needs a full Python installation directory or find_package() will fail.
      FOR /F "delims=" %%h IN ('!python_exe! -c "import sys; print(sys.exec_prefix)"') DO (
        set "python_dir=%%h"
      )
    )
  )
)
if not defined python_dir exit /b 1
"%python_dir%\python.exe" --version || exit /b 1
set "PYTHONHOME=%python_dir%"
set "PATH=%PYTHONHOME%;%PATH%"

REM Detect SWIG and resolve SWIG_DIR/SWIG_EXECUTABLE for CMake. WinGet
REM installs swig.exe as a symlink whose -swiglib reports a path relative to
REM the shim directory, not the real installation. When that happens, resolve
REM the symlink target with 'dir /AL' and point CMake at the real executable.
set swig_cmake_flags=
set swig_found=
FOR /F "delims=" %%s IN ('where swig.exe 2^>nul') DO if not defined swig_found set "swig_found=%%s"
if defined swig_found (
  FOR /F "delims=" %%d IN ('"!swig_found!" -swiglib') DO set "swig_lib=%%d"
  if exist "!swig_lib!\swig.swg" (
    set "swig_cmake_flags=-DSWIG_DIR=!swig_lib!"
  ) else (
    REM -swiglib returned an invalid path; check if the exe is a symlink.
    FOR /F "tokens=2 delims=[]" %%t IN ('dir /AL "!swig_found!" 2^>nul ^| findstr /C:"SYMLINK"') DO (
      if exist "%%~dptLib\swig.swg" (
        set "swig_cmake_flags=-DSWIG_EXECUTABLE=%%t -DSWIG_DIR=%%~dptLib"
      )
    )
  )
  if defined swig_cmake_flags (
    echo Found SWIG: !swig_found!
    echo SWIG flags: !swig_cmake_flags!
  ) else (
    echo WARNING: swig.exe found but could not resolve SWIG library directory
  )
)

set "VSCMD_START_DIR=%build_dir%"

exit /b 0

::=============================================================================

::==============================================================================
:: Verify that the generated MSI has LLVM's permanent UpgradeCode.
::==============================================================================
:verify_msi_upgrade_code
:: This code has to match the value in llvm/CMakeLists.txt
set "expected_upgrade_code=B08613CD-8BD0-4FB6-8937-621936604DE3"
set "msi_path="
for %%f in (*.msi) do (
  if defined msi_path (
    echo Found more than one MSI in %cd%; cannot determine which one to verify.
    exit /b 1
  )
  set "msi_path=%%~ff"
)
if not defined msi_path (
  echo No MSI found in %cd%.
  exit /b 1
)

:: Query the MSI's UpgradeCode through the Windows Installer COM API. WiX's
:: dark.exe would do this too, but it is deprecated and removed in newer WiX.
set "msi_query=SELECT Value FROM Property WHERE Property='UpgradeCode'"
set "ps_cmd=$i = New-Object -ComObject WindowsInstaller.Installer;"
set "ps_cmd=%ps_cmd% $db = $i.OpenDatabase($env:msi_path, 0);"
set "ps_cmd=%ps_cmd% $v = $db.OpenView($env:msi_query);"
set "ps_cmd=%ps_cmd% $v.Execute();"
set "ps_cmd=%ps_cmd% $v.Fetch().StringData(1).Trim('{', '}')"

set "actual_upgrade_code="
for /f %%i in ('powershell -NoProfile -Command "%ps_cmd%"') do (
  set "actual_upgrade_code=%%i"
)
if not defined actual_upgrade_code (
  echo Failed to read the UpgradeCode from "%msi_path%".
  exit /b 1
)
if /i not "%actual_upgrade_code%"=="%expected_upgrade_code%" (
  echo Unexpected UpgradeCode %actual_upgrade_code% in "%msi_path%".
  echo Expected %expected_upgrade_code%.
  exit /b 1
)
echo Verified MSI UpgradeCode: %expected_upgrade_code%
exit /b 0

::=============================================================================

::==============================================================================
:: Verify checksum.
::==============================================================================
:verify_checksum
cmake -E %2sum %1 > %1.%2sum
echo %3  %1> %1.%2sum.orig
cmake -E compare_files --ignore-eol %1.%2sum %1.%2sum.orig
if %ERRORLEVEL% NEQ 0 (
  echo verify_checksum failed for %1
  exit /b 1
)
exit /b 0

::==============================================================================
:: Build libxml.
::==============================================================================
:do_build_libxml
mkdir libxmlbuild
cd libxmlbuild
cmake -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=install ^
  -DBUILD_SHARED_LIBS=OFF -DLIBXML2_WITH_C14N=OFF -DLIBXML2_WITH_CATALOG=OFF ^
  -DLIBXML2_WITH_DEBUG=OFF -DLIBXML2_WITH_DOCB=OFF -DLIBXML2_WITH_FTP=OFF ^
  -DLIBXML2_WITH_HTML=OFF -DLIBXML2_WITH_HTTP=OFF -DLIBXML2_WITH_ICONV=OFF ^
  -DLIBXML2_WITH_ICU=OFF -DLIBXML2_WITH_ISO8859X=OFF -DLIBXML2_WITH_LEGACY=OFF ^
  -DLIBXML2_WITH_LZMA=OFF -DLIBXML2_WITH_MEM_DEBUG=OFF -DLIBXML2_WITH_MODULES=OFF ^
  -DLIBXML2_WITH_OUTPUT=ON -DLIBXML2_WITH_PATTERN=OFF -DLIBXML2_WITH_PROGRAMS=OFF ^
  -DLIBXML2_WITH_PUSH=OFF -DLIBXML2_WITH_PYTHON=OFF -DLIBXML2_WITH_READER=OFF ^
  -DLIBXML2_WITH_REGEXPS=OFF -DLIBXML2_WITH_RUN_DEBUG=OFF -DLIBXML2_WITH_SAX1=ON ^
  -DLIBXML2_WITH_SCHEMAS=OFF -DLIBXML2_WITH_SCHEMATRON=OFF -DLIBXML2_WITH_TESTS=OFF ^
  -DLIBXML2_WITH_THREADS=ON -DLIBXML2_WITH_THREAD_ALLOC=OFF -DLIBXML2_WITH_TREE=ON ^
  -DLIBXML2_WITH_VALID=OFF -DLIBXML2_WITH_WRITER=OFF -DLIBXML2_WITH_XINCLUDE=OFF ^
  -DLIBXML2_WITH_XPATH=OFF -DLIBXML2_WITH_XPTR=OFF -DLIBXML2_WITH_ZLIB=OFF ^
  -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  ../../libxml2-v%libxml_version% || exit /b 1
ninja install || exit /b 1
set libxmldir=%cd%\install
set "libxmldir=%libxmldir:\=/%"
cd ..
exit /b 0

::==============================================================================
:: Build zlib.
::==============================================================================
:do_build_zlib
mkdir zlibbuild
cd zlibbuild
cmake -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=install ^
  -DZLIB_BUILD_TESTING=OFF -DZLIB_BUILD_SHARED=OFF -DZLIB_BUILD_STATIC=ON ^
  -DZLIB_INSTALL=ON -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  ../../zlib-%zlib_version% || exit /b 1
ninja install || exit /b 1
set zlibdir=%cd%\install
set "zlibdir=%zlibdir:\=/%"
cd ..
exit /b 0

::==============================================================================
:: Build zstd.
::==============================================================================
:do_build_zstd
mkdir zstdbuild
cd zstdbuild
cmake -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=install ^
  -DZSTD_BUILD_PROGRAMS=ON -DZSTD_BUILD_TESTS=OFF -DZSTD_BUILD_STATIC=ON ^
  -DZSTD_BUILD_SHARED=OFF -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded ^
  ../../zstd-%zstd_version%/build/cmake || exit /b 1
ninja install || exit /b 1
set zstddir=%cd%\install
set "zstddir=%zstddir:\=/%"
cd ..
exit /b 0

::==============================================================================
:: Generate a PGO profile.
::==============================================================================
:do_generate_profile
REM Build Clang with instrumentation.
mkdir instrument
cd instrument
cmake -GNinja %cmake_flags% -DLLVM_TARGETS_TO_BUILD=Native ^
  -DLLVM_BUILD_INSTRUMENTED=IR %llvm_src%\llvm || exit /b 1
ninja clang || exit /b 1
set instrumented_clang=%cd:\=/%/bin/clang-cl.exe
cd ..
REM Use that to build part of llvm to generate a profile.
mkdir train
cd train
cmake -GNinja %cmake_flags% ^
  -DCMAKE_C_COMPILER=%instrumented_clang% ^
  -DCMAKE_CXX_COMPILER=%instrumented_clang% ^
  -DLLVM_ENABLE_PROJECTS=clang ^
  -DLLVM_TARGETS_TO_BUILD=Native ^
  %llvm_src%\llvm || exit /b 1
REM Drop profiles generated from running cmake; those are not representative.
del ..\instrument\profiles\*.profraw
ninja tools/clang/lib/Sema/CMakeFiles/obj.clangSema.dir/Sema.cpp.obj
cd ..
set profile=%cd:\=/%/profile.profdata
%stage0_bin_dir%\llvm-profdata merge -output=%profile% instrument\profiles\*.profraw || exit /b 1
set common_compiler_flags=%common_compiler_flags% -Wno-backend-plugin
set cmake_profile_flags=-DLLVM_PROFDATA_FILE=%profile% ^
  -DCMAKE_C_FLAGS="%common_compiler_flags%" ^
  -DCMAKE_CXX_FLAGS="%common_compiler_flags%"
exit /b 0

::=============================================================================
:: Parse command line arguments.
:: The format for the arguments is:
::   Boolean: --option
::   Value:   --option<separator>value
::     with <separator> being: space, colon, semicolon or equal sign
::
:: Command line usage example:
::   my-batch-file.bat --build --type=release --version 123
:: It will create 3 variables:
::   'build' with the value 'true'
::   'type' with the value 'release'
::   'version' with the value '123'
::
:: Usage:
::   set "build="
::   set "type="
::   set "version="
::
::   REM Parse arguments.
::   call :parse_args %*
::
::   if defined build (
::     ...
::   )
::   if %type%=='release' (
::     ...
::   )
::   if %version%=='123' (
::     ...
::   )
::=============================================================================
:parse_args
  set "arg_name="
  :parse_args_start
  if "%1" == "" (
    :: Set a seen boolean argument.
    if "%arg_name%" neq "" (
      set "%arg_name%=true"
    )
    goto :parse_args_done
  )
  set aux=%1
  if "%aux:~0,2%" == "--" (
    :: Set a seen boolean argument.
    if "%arg_name%" neq "" (
      set "%arg_name%=true"
    )
    set "arg_name=%aux:~2,250%"
  ) else (
    set "%arg_name%=%1"
    set "arg_name="
  )
  shift
  goto :parse_args_start

:parse_args_done
exit /b 0
