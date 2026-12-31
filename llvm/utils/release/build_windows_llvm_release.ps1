<#
.SYNOPSIS
    Script for building the LLVM installer on Windows,
    used for the releases at https://github.com/llvm/llvm-project/releases

.DESCRIPTION
    Builds LLVM release packages for Windows (x64, arm64).
    Performs a 2-stage build with a ThinLTO final stage and optional PGO.
    x64 packages also include the compiler-rt libraries for i686-pc-windows-msvc
    (sanitizers, fuzzer, profile, builtins), to build and link 32-bit x86 code.
    Can bootstrap a fresh VM by installing all prerequisites, except for
    PowerShell 7, which this script runs under. On a fresh VM, install it
    first, then start the build from a new console:
      winget install --id Microsoft.PowerShell --source winget
      pwsh -ExecutionPolicy Bypass -File build_windows_llvm_release.ps1 -Unattended -InstallPrerequisites

    Builds for the architecture reported by PROCESSOR_ARCHITECTURE, using the
    local source tree and auto-detected Python. Use -DownloadSource to download
    a tagged release tarball instead.

    Build steps (in order):
      1. dependencies - Build libxml2, zlib, and zstd (inside stage 1 directory)
      2. stage1       - Build the stage 1 bootstrap compiler with the host compiler
      3. pgo          - PGO instrumented build + training + profile merge
      4. stage2       - Build the stage 2 self-hosted compiler with stage 1 clang
      5. package      - Create WiX MSI installer
      6. tarball      - Generate full install tarball

    Test failures do not stop the build. The failed test targets are listed
    when the build finishes, so they can be reviewed before publishing.
    The test dependencies are built first, so a test that fails to compile
    or link still stops the build.

.PARAMETER Version
    LLVM version string (e.g. "19.1.0"). If omitted, auto-detected from
    the local source tree. Required with -DownloadSource.

.PARAMETER DownloadSource
    Download and extract the tagged release source tarball from GitHub
    instead of using the local source tree. Requires -Version.

.PARAMETER ForceMSVC
    Force using MSVC (cl.exe) as the stage 0 host compiler instead of the
    official LLVM release. Skips the LLVM release prerequisite.

.PARAMETER FastBuild
    Build only the stage 1 tools needed by stage 2 and skip the remaining
    stage 1 targets, stage 1 tests, and PGO. Stage 2 tests still run.

.PARAMETER InstallPrerequisites
    Install build prerequisites (Visual Studio, official LLVM release, CMake,
    Python and its psutil module, etc.) before building. An existing Visual
    Studio installation is used; otherwise Build Tools 2026 are installed.
    On ARM64, the Python installed is an ARM64 one, for LLDB.
    Requests administrator elevation once for the entire prerequisite
    installation when the current shell is not elevated.

.PARAMETER Unattended
    Never prompt for input. Missing prerequisites cause the build to fail
    unless -InstallPrerequisites is also specified. An existing build
    directory must be resumed with -StartAt or removed beforehand. Run
    from an elevated shell when using -InstallPrerequisites.

.PARAMETER StartAt
    Resume a previous build from a specific step. Artifacts from earlier
    steps must already exist on disk. The step being restarted gets a
    clean directory; earlier steps are skipped entirely.

    Valid steps: dependencies, stage1, pgo, stage2, package, tarball

.EXAMPLE
    .\build_windows_llvm_release.ps1
    Build for the current process architecture using the local source tree.

.EXAMPLE
    .\build_windows_llvm_release.ps1 -Version 19.1.0 -DownloadSource
    Download version 19.1.0 sources and build for the current process architecture.

.EXAMPLE
    .\build_windows_llvm_release.ps1 -InstallPrerequisites
    Install prerequisites, then build for the current process architecture.

.EXAMPLE
    .\build_windows_llvm_release.ps1 -Unattended -InstallPrerequisites
    From an elevated shell, install prerequisites and build without prompts.

.EXAMPLE
    .\build_windows_llvm_release.ps1 -StartAt stage2
    Resume from stage 2 (reuses the stage 1 bootstrap compiler and PGO profile).

.EXAMPLE
    .\build_windows_llvm_release.ps1 -StartAt package
    Resume at WiX MSI packaging, then regenerate the portable archive.

.NOTES
    Requires PowerShell 7 (pwsh). Windows PowerShell 5.1 stops with a version
    error.

    PROCESSOR_ARCHITECTURE must be AMD64 or ARM64. Python is auto-detected from
    PATH. An ARM64 build needs an ARM64 Python first on PATH, for LLDB. Use
    -InstallPrerequisites to install it automatically.

    Environment variables:
      PROCESSOR_ARCHITECTURE - Selects the build architecture (AMD64 or ARM64).
      LLVM_NINJA_OVERRIDE  - Override the ninja binary and optionally provide
                             extra flags. The first token is the executable,
                             remaining tokens are prepended to every ninja
                             invocation, except the PGO training step, which
                             always runs plain ninja.
                             Example: LLVM_NINJA_OVERRIDE="myninja.exe --flag1 --flag2"
#>

# Windows PowerShell 5.1 stops with this version error even when the file
# uses PowerShell 7 syntax.
#Requires -Version 7.0

# CmdletBinding rejects unknown parameters, such as a misspelled switch.
[CmdletBinding()]
param(
    [string]$Version,
    [switch]$DownloadSource,
    [switch]$ForceMSVC,
    [switch]$FastBuild,
    [switch]$InstallPrerequisites,
    [switch]$Unattended,
    [ValidateSet('dependencies','stage1','pgo','stage2','package','tarball')]
    [string]$StartAt
)

#===============================================================================
# Step-resume support
#===============================================================================

$script:StepOrder   = @('dependencies','stage1','pgo','stage2','package','tarball')
# ValidateSet ignores case, but Test-ShouldRun looks steps up by exact name.
# $null when -StartAt is not given.
$script:StartAtStep = $script:StepOrder | Where-Object { $_ -eq $StartAt }

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:ReleaseScriptRoot = $PSScriptRoot
# LLVM's cmake_minimum_required. An older CMake is ignored during validation,
# so it is reported as a missing prerequisite before any build starts.
$script:MinimumCMakeVersion = [version]'3.31.0'
$script:BuildArch = switch ($env:PROCESSOR_ARCHITECTURE) {
    'AMD64' { 'amd64' }
    'ARM64' { 'arm64' }
    default { throw "Unsupported PROCESSOR_ARCHITECTURE: '$env:PROCESSOR_ARCHITECTURE'. Expected AMD64 or ARM64." }
}

# Release tags exist only for released versions. The version detected from a
# development tree does not name one, so the download needs -Version.
if ($DownloadSource -and -not $Version) {
    throw '-DownloadSource requires -Version (for example, -Version 19.1.0).'
}

# Test targets that failed. They are reported at the end instead of stopping
# the build, so that a test failure does not prevent packaging.
$script:FailedTestTargets = [System.Collections.Generic.List[object]]::new()


# Ninja override: allow using a custom ninja binary with extra flags.
# Usage: $env:LLVM_NINJA_OVERRIDE = "myninja.exe --flag1 --flag2"
if ($env:LLVM_NINJA_OVERRIDE) {
    $Tokens = @($env:LLVM_NINJA_OVERRIDE.Trim() -split '\s+')
    $script:NinjaCommand  = $Tokens[0]
    [string[]]$script:NinjaExtraArgs = if ($Tokens.Count -gt 1) { $Tokens[1..($Tokens.Count - 1)] } else { @() }
    Write-Host "Using custom ninja: $($script:NinjaCommand)" -ForegroundColor Cyan
    if ($script:NinjaExtraArgs.Count -gt 0) {
        Write-Host "  Extra ninja args: $($script:NinjaExtraArgs -join ' ')" -ForegroundColor Cyan
    }
} else {
    $script:NinjaCommand  = 'ninja'
    $script:NinjaExtraArgs = @()
}

#===============================================================================
#===============================================================================
# Shared release helpers
#===============================================================================
# Keep these dot-sourced so shared $script: state and functions stay in this scope.
$WindowsScriptDir = Join-Path $script:ReleaseScriptRoot 'windows'
. (Join-Path $WindowsScriptDir 'Common.ps1')
. (Join-Path $WindowsScriptDir 'Prerequisites.ps1')
. (Join-Path $WindowsScriptDir 'Toolchain.ps1')
. (Join-Path $WindowsScriptDir 'ThirdParty.ps1')
. (Join-Path $WindowsScriptDir 'Package.ps1')
. (Join-Path $WindowsScriptDir 'Build.ps1')

#===============================================================================
# Main
#===============================================================================

# Restore the caller's environment when the script ends, as setlocal did in
# the batch script that this one replaces. Nothing above changes the
# environment.
$SavedEnvironment = Get-ProcessEnvironment
$PushedBuildDir = $false
try {
    # Filter out tests that are known to fail.
    # TODO: Remove this once the fixes for the remaining failures (mainly ASan
    # with the static CRT, /MT) have landed; see the discussion in
    # https://github.com/llvm/llvm-project/pull/228528.
    $env:LIT_FILTER_OUT = "gh110231.cpp|crt_initializers.cpp|init-order-atexit.cpp|use_after_return_linkage.cpp|initialization-bug.cpp|initialization-bug-no-global.cpp|trace-malloc-unbalanced.test|trace-malloc-2.test|TraceMallocTest|TestLockFileExclusive"

    # Install prerequisites if requested
    if ($InstallPrerequisites) {
        Install-Prerequisites
    }

    # Offer to install missing tools in interactive mode, then validate again.
    $Missing = @(Get-MissingPrerequisites)
    if ($Missing.Count -gt 0 -and -not $InstallPrerequisites -and -not $Unattended) {
        Write-Host "Missing prerequisites: $($Missing -join ', ')" -ForegroundColor Yellow
        $Answer = Read-Host "Install prerequisites (including Visual Studio Build Tools if needed)? [y/N]"
        if ($Answer -eq 'y' -or $Answer -eq 'Y') {
            Install-Prerequisites
            $Missing = @(Get-MissingPrerequisites)
        } else {
            Write-Host "Prerequisites were not installed. Aborted."
            exit 1
        }
    }

    if ($Missing.Count -gt 0) {
        Write-Host ""
        throw ("Missing prerequisites: $($Missing -join ', ')`n" +
            "Run the script with -InstallPrerequisites to install them, or install manually.")
    }

    if ($DownloadSource -and -not $StartAt) {
        Assert-SevenZipSymlinkSupport
    }
    Write-SubStep "All prerequisites found."

    # Detect Visual Studio
    $VsDevCmd = Find-VisualStudio

    # Determine LLVM source directory
    if ($DownloadSource) {
        $LLVMSrc = $null  # Set after the build directory is known.
    } else {
        $LLVMSrc = Resolve-Path (Join-Path $script:ReleaseScriptRoot '..\..\..') | Select-Object -ExpandProperty Path
    }

    # Use the specified version, or detect it from the local source tree.
    # -DownloadSource always has -Version (checked above).
    if ($Version) {
        $PackageVersion = $Version
        Write-Host "Using specified version: $PackageVersion"
    } else {
        $VersionInfo = Get-LLVMVersionFromSource -SourceDir $LLVMSrc
        $PackageVersion = $VersionInfo.Full
        Write-Host "Auto-detected LLVM version from source: $PackageVersion"
    }

    $Revision = "llvmorg-$PackageVersion"
    $BuildDir = Join-Path $PWD "llvm_package_$PackageVersion"
    $ThirdPartyDir = Join-Path $BuildDir 'third_party'

    Write-Step "Configuration"
    Write-Host "  Revision:        $Revision"
    Write-Host "  Package version: $PackageVersion"
    Write-Host "  Build dir:       $BuildDir"
    Write-Host "  Architecture:    $script:BuildArch"

    if ($StartAt) {
        # Resuming from a specific step: validate that the build directory exists.
        if (-not (Test-Path $BuildDir)) {
            throw "Build directory does not exist: $BuildDir`nCannot use -StartAt without a previous build. Run a full build first."
        }
        Write-Host "  Resuming from step: $($script:StartAtStep)" -ForegroundColor Yellow
    } else {
        # Full build: prompt to delete existing build directory.
        if (Test-Path $BuildDir) {
            if ($Unattended) {
                throw "Build directory already exists: $BuildDir`nUse -StartAt to resume it, or remove it before running an unattended full build."
            }
            $Answer = Read-Host "Build directory already exists: $BuildDir`nDelete and re-create it? [y/N]"
            if ($Answer -ne 'y' -and $Answer -ne 'Y') {
                Write-Host "Aborted."
                exit 1
            }
            Remove-ItemWithoutProgress -LiteralPath $BuildDir -Recurse -Force
        }
    }

    New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
    Push-Location $BuildDir
    $PushedBuildDir = $true

    # Download source if requested (skip when resuming with -StartAt)
    if ($DownloadSource) {
        $LLVMSrc = Join-Path $BuildDir 'llvm-project'
    }
    if ($DownloadSource -and -not $StartAt) {
        Write-Step "Downloading $Revision"
        # --fail turns an HTTP error, such as a missing tag, into a failure
        # here instead of an error page that 7-Zip later rejects.
        Invoke-NativeCommand curl.exe -L --fail `
            "https://github.com/llvm/llvm-project/archive/$Revision.zip" -o src.zip
        Invoke-NativeCommand 7z x src.zip
        Get-ChildItem -Directory -Filter 'llvm-project-*' |
            Rename-Item -NewName 'llvm-project'
    }
    if ($DownloadSource) {
        Assert-PathExists -Path $LLVMSrc -Description 'downloaded LLVM source directory'
    }

    # Keep third-party archives and extracted sources together.
    New-Item -ItemType Directory -Path $ThirdPartyDir -Force | Out-Null
    Install-ThirdPartySources -Directory $ThirdPartyDir -SkipExisting:([bool]$StartAt)

    # Preserve original PATH
    $script:OriginalPath = $env:PATH

    # Common flags
    $CommonCompilerFlags = '-DLIBXML_STATIC -D_SILENCE_NONFLOATING_COMPLEX_DEPRECATION_WARNING'
    # Stage 2 release flags without LTO. The PGO instrumented compiler uses
    # them too, so that its functions have the control flow that the profile
    # is later applied to. It is built without ThinLTO to keep it fast.
    $ReleaseCFlags = '/O2 /Ob2 /DNDEBUG -fstrict-aliasing'
    $ReleaseCxxFlags = "$ReleaseCFlags -Wno-unused-template"
    $InstrumentCMakeFlags = @(
        "CMAKE_C_FLAGS_RELEASE=$ReleaseCFlags"
        "CMAKE_CXX_FLAGS_RELEASE=$ReleaseCxxFlags"
    )
    # -FastBuild skips ThinLTO to keep the build time down.
    $LtoFlags = if ($FastBuild) { '' } else { ' -flto=thin -fsplit-lto-unit' }
    $WpvFlags = if ($FastBuild) { '' } else { ' -fwhole-program-vtables' }
    $Stage2CMakeFlags = @(
        # Pass the stage 1 bootstrap assembler to OpenMP's runtimes build too.
        'LLVM_EXTERNAL_PROJECT_PASSTHROUGH=CMAKE_ASM_MASM_COMPILER'
        # Early CMake probes need ThinLTO, and whole-program vtables require
        # every ThinLTO unit to use the same splitting mode.
        "CMAKE_C_FLAGS_RELEASE=$ReleaseCFlags$LtoFlags"
        "CMAKE_CXX_FLAGS_RELEASE=$ReleaseCxxFlags$LtoFlags$WpvFlags"
    )
    if (-not $FastBuild) { $Stage2CMakeFlags += 'LLVM_ENABLE_LTO=THIN' }
    $CommonCMakeFlags = @(
        "CMAKE_BUILD_TYPE=Release"
        "LLVM_ENABLE_ASSERTIONS=OFF"
        "LLVM_INSTALL_TOOLCHAIN_ONLY=ON"
        # lit retries each failing test once without rerunning passing tests.
        "LLVM_LIT_ARGS=-sv --max-retries-per-test=1"
        'LLVM_TARGETS_TO_BUILD="AArch64;ARM;X86;BPF;WebAssembly;RISCV;NVPTX"'
        "LLVM_BUILD_LLVM_C_DYLIB=ON"
        "Python3_FIND_REGISTRY=NEVER"
        "PACKAGE_VERSION=$PackageVersion"
        'CMAKE_CL_SHOWINCLUDES_PREFIX="Note: including file: "'
        "LLVM_ENABLE_LIBXML2=FORCE_ON"
        "CLANG_ENABLE_LIBXML2=OFF"
        "LLVM_ENABLE_ZLIB=FORCE_ON"
        "LLVM_ENABLE_ZSTD=FORCE_ON"
        "CMAKE_C_FLAGS=`"$CommonCompilerFlags`""
        "CMAKE_CXX_FLAGS=`"$CommonCompilerFlags`""
        # libxml2 2.15 needs bcrypt on executable and shared links.
        "CMAKE_EXE_LINKER_FLAGS=bcrypt.lib"
        "CMAKE_SHARED_LINKER_FLAGS=bcrypt.lib"
        "LLVM_ENABLE_RPMALLOC=ON"
        'LLVM_ENABLE_PROJECTS="clang;lld"'
        'LLVM_ENABLE_RUNTIMES="compiler-rt"'
        "COMPILER_RT_BUILD_ORC=OFF"
        # Configure WiX explicitly so llvm/CMakeLists.txt sets its MSI
        # compression, install scope, and permanent UpgradeCode.
        "CPACK_GENERATOR=WIX"
    )

    # Build each requested architecture
    $BuildParams = @{
        VsDevCmd             = $VsDevCmd
        LLVMSrc              = $LLVMSrc
        BuildDir             = $BuildDir
        ThirdPartyDir        = $ThirdPartyDir
        PackageVersion       = $PackageVersion
        CommonCMakeFlags     = $CommonCMakeFlags
        CommonCompilerFlags  = $CommonCompilerFlags
        Stage2CMakeFlags     = $Stage2CMakeFlags
        InstrumentCMakeFlags = $InstrumentCMakeFlags
        UseFastBuild         = $FastBuild
    }

    Build-Architecture -Arch $script:BuildArch @BuildParams

    Write-Step "Build complete!"
    Write-Host "Packages are in: $BuildDir" -ForegroundColor Green
    Write-TestFailureSummary

} finally {
    if ($PushedBuildDir) {
        Pop-Location
    }
    Restore-ProcessEnvironment -Saved $SavedEnvironment
}
