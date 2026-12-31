# Prerequisite discovery and installation for Windows release builds.

function Find-Wix314Bin {
    # Prefer WiX found on PATH before checking the standard install locations.
    # CPack finds WiX through PATH, so the directory found is put first: an
    # older candle/light pair can appear before the installed 3.14 tools
    # (for example, in an Unreal SDK).
    $BinDirs = @(Get-Command candle -All -CommandType Application -ErrorAction SilentlyContinue |
        ForEach-Object { Split-Path -Parent $_.Source })
    $BinDirs += @(
        "${env:ProgramFiles(x86)}\WiX Toolset v3.14\bin"
        "$env:ProgramFiles\WiX Toolset v3.14\bin"
    )

    foreach ($BinDir in ($BinDirs | Select-Object -Unique)) {
        $CandlePath = Join-Path $BinDir 'candle.exe'
        $LightPath = Join-Path $BinDir 'light.exe'
        if (-not (Test-Path -LiteralPath $CandlePath -PathType Leaf) -or
            -not (Test-Path -LiteralPath $LightPath -PathType Leaf)) { continue }
        if ((Get-Item -LiteralPath $CandlePath).VersionInfo.FileVersion -notlike '3.14.*' -or
            (Get-Item -LiteralPath $LightPath).VersionInfo.FileVersion -notlike '3.14.*') {
            continue
        }
        try {
            & $CandlePath -? *> $null
            if ($LASTEXITCODE -ne 0) { continue }
            & $LightPath -? *> $null
            if ($LASTEXITCODE -eq 0) {
                Add-PathFirst $BinDir
                return $BinDir
            }
        } catch {
            # Try the next WiX installation location.
        }
    }
    return $null
}

function Get-CMakeVersion {
    param([Parameter(Mandatory)][string]$Path)

    try {
        $VersionOutput = (& $Path --version 2>&1 | Out-String)
        # Accept a suffix such as -rc1 or Visual Studio's -msvc6; keep the
        # numeric part only.
        if ($LASTEXITCODE -ne 0 -or
            $VersionOutput -notmatch '(?m)^cmake version (\d+(?:\.\d+){1,3})(?:-\S+)?\s*$') {
            return $null
        }
        return [version]$Matches[1]
    } catch {
        return $null
    }
}

function Find-CMakeExecutable {
    # Prefer the first usable version on PATH, then the standard CMake
    # installation, and finally CMake bundled with any Visual Studio instance.
    $Candidates = @()
    foreach ($PathDir in ($env:PATH -split ';')) {
        if ($PathDir) {
            # Join-Path throws for an entry on a drive that does not exist.
            $Candidates += [System.IO.Path]::Combine($PathDir, 'cmake.exe')
        }
    }

    if ($env:ProgramFiles) {
        $Candidates += Join-Path $env:ProgramFiles 'CMake\bin\cmake.exe'
    }

    $VsInstallPaths = @()
    if ($env:VSINSTALLDIR) {
        $VsInstallPaths += $env:VSINSTALLDIR
    }
    $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path -LiteralPath $VsWhere -PathType Leaf) {
        try {
            $VsInstallPaths += @(& $VsWhere -all -products '*' -property installationPath 2>$null)
        } catch {
            # CMake may still be available through PATH or the standard install.
        }
    }
    foreach ($VsInstallPath in ($VsInstallPaths | Where-Object { $_ } | Select-Object -Unique)) {
        $Candidates += Join-Path $VsInstallPath 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    }

    foreach ($Candidate in ($Candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { continue }

        $Version = Get-CMakeVersion -Path $Candidate
        if ($null -eq $Version -or $Version -lt $script:MinimumCMakeVersion) {
            if ($null -ne $Version) {
                Write-SubStep "Ignoring CMake $Version at $Candidate; LLVM needs $($script:MinimumCMakeVersion) or newer."
            }
            continue
        }

        # Put the selected directory first so every later `cmake` invocation
        # uses the validated executable, even if an older one appeared earlier.
        Add-PathFirst (Split-Path -Parent $Candidate)
        return $Candidate
    }

    return $null
}

function Find-Executable {
    <#
    .SYNOPSIS
        Returns the path of the first $Name.exe that runs, looking on PATH
        and then in $Directories, or $null. Puts the directory of the one
        found first on PATH, unless PATH already finds it first: an existing
        installation may not have added itself to PATH.
    #>
    param(
        [Parameter(Mandatory)][string]$Name,
        # Arguments that make a working executable exit with code 0. Without
        # them, any file found is accepted.
        [string[]]$Probe = @(),
        [string[]]$Directories = @()
    )

    $OnPath = @(Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue |
        ForEach-Object Source)
    $Candidates = $OnPath + @($Directories | ForEach-Object { Join-Path $_ "$Name.exe" })
    foreach ($Candidate in ($Candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { continue }
        if ($Probe) {
            try {
                & $Candidate @Probe *> $null
                if ($LASTEXITCODE -ne 0) { continue }
            } catch {
                continue
            }
        }
        if ($Candidate -ne ($OnPath | Select-Object -First 1)) {
            Add-PathFirst (Split-Path -Parent $Candidate)
        }
        return $Candidate
    }
    return $null
}

function Find-OfficialLlvmBin {
    $BinDir = Join-Path $env:ProgramFiles 'LLVM\bin'
    $ClangCl = Join-Path $BinDir 'clang-cl.exe'
    $LldLink = Join-Path $BinDir 'lld-link.exe'
    if ((Test-Path -LiteralPath $ClangCl -PathType Leaf) -and
        (Test-Path -LiteralPath $LldLink -PathType Leaf) -and
        (Test-ExecutableVersion -Path $ClangCl) -and
        (Test-ExecutableVersion -Path $LldLink)) {
        return $BinDir
    }
    return $null
}

# The tools that the build needs, checked by Get-MissingPrerequisites and
# installed by Install-Prerequisites with winget (1.7 or newer, for
# --skip-dependencies).
#   Find      - returns the tool's path, or $null when it is missing or unusable.
#   Version   - the winget package version to install; the latest by default.
#   Arguments - more winget arguments.
#   Verify    - after an install, look for the tool again: 'Strict' requires
#               winget to succeed too, 'Lenient' accepts a winget error when
#               the tool is usable. Tools without it are found through PATH
#               entries that this session only gets after all installs, so
#               winget's exit code decides.
#   UnlessForceMSVC - not needed with -ForceMSVC.
# Optional keys are read with [] because strict mode rejects reading a
# missing key as a property.
$script:Prerequisites = @(
    # LLVM warns below the CMake version it announces; see Find-CMakeExecutable.
    @{ Name = 'CMake'; WingetId = 'Kitware.CMake'; Verify = 'Lenient'
       Find = { Find-CMakeExecutable } }
    @{ Name = 'Ninja'; WingetId = 'Ninja-build.Ninja'
       Find = { Find-Executable ninja } }
    # An ARM64 build needs an ARM64 Python; name the architecture instead of
    # relying on winget's choice.
    @{ Name = 'Python'; WingetId = 'Python.Python.3.13'
       Arguments = @(if ($script:BuildArch -eq 'arm64') { '--architecture', 'arm64' })
       Find = { Find-Python } }
    # 7-Zip 21.x+ needs permission to create source archive symlinks.
    @{ Name = '7-Zip'; WingetId = '7zip.7zip'; Verify = 'Lenient'
       Find = {
           Find-Executable 7z -Probe '-?' -Directories @(
               "$env:ProgramFiles\7-Zip"
               "${env:ProgramFiles(x86)}\7-Zip"
           )
       } }
    # WiX Toolset 3.14 for MSI packaging. Its manifest lists the NetFx3
    # Windows feature, but WiX 3.14 runs on .NET Framework 4.x, and its
    # installer brings .NET Framework 4.6.2 when missing. Stop winget from
    # trying to enable .NET Framework 3.5.
    @{ Name = 'WiX 3.14'; WingetId = 'WiXToolset.WiXToolset'; Version = '3.14.1.8722'
       Arguments = @('--skip-dependencies'); Verify = 'Strict'
       Find = { Find-Wix314Bin } }
    @{ Name = 'Git'; WingetId = 'Git.Git'
       Find = { Find-Executable git } }
    # SWIG 4 or newer for LLDB; winget installs the latest.
    @{ Name = 'SWIG'; WingetId = 'SWIG.SWIG'
       Find = { Find-Executable swig } }
    # Perl is needed for the OpenMP run-time.
    @{ Name = 'Perl'; WingetId = 'StrawberryPerl.StrawberryPerl'
       Find = { Find-Executable perl } }
    # GNU Make is needed by LLDB API tests.
    @{ Name = 'Make'; WingetId = 'GnuWin32.Make'; Verify = 'Lenient'
       Find = {
           Find-Executable make -Probe '--version' -Directories @(
               "${env:ProgramFiles(x86)}\GnuWin32\bin"
               "$env:ProgramFiles\GnuWin32\bin"
           )
       } }
    # The stage 0 clang-cl and lld-link tools.
    @{ Name = 'LLVM release'; WingetId = 'LLVM.LLVM'
       Arguments = @('--exact', '--source', 'winget'); Verify = 'Lenient'; UnlessForceMSVC = $true
       Find = { Find-OfficialLlvmBin } }
)

function Get-MissingPrerequisites {
    <#
    .SYNOPSIS
        Applies PATH fixups, checks required build tools, and returns the
        names of any that are missing.
    #>
    Write-Step "Validating prerequisites"

    # Fix up PATH for tools that install to well-known non-PATH locations.
    $PathFixups = @(
        "$env:ProgramFiles\Git\usr\bin"                     # sh, bash, sed, grep (needed by tests)
        "${env:ProgramFiles(x86)}\GnuWin32\bin"             # make (GnuWin32 default)
        "$env:ProgramFiles\GnuWin32\bin"                    # make (alt location)
    )
    foreach ($Dir in $PathFixups) {
        if ((Test-Path $Dir) -and ($env:PATH -notlike "*$Dir*")) {
            $env:PATH = "$env:PATH;$Dir"
            Write-SubStep "Added to PATH: $Dir"
        }
    }

    $Missing = @()
    foreach ($Tool in $script:Prerequisites) {
        if ($Tool['UnlessForceMSVC'] -and $ForceMSVC) { continue }
        $ToolPath = & $Tool.Find
        if ($ToolPath) {
            Write-SubStep "$($Tool.Name): $ToolPath"
        } else {
            $Missing += $Tool.Name
        }
    }

    # Lit disables the Python user site when running tests. Check the Python
    # installation itself so timeouts and tests requiring them stay available.
    # Skip it when Python is missing, so Find-Python does not repeat its message.
    if ('Python' -notin $Missing) {
        $PythonExecutable = Find-Python
        if (Test-PythonPsutil -PythonExecutable $PythonExecutable) {
            Write-SubStep "Python psutil: $PythonExecutable"
        } else {
            $Missing += 'Python psutil'
        }
    }

    return $Missing
}

function Assert-SevenZipSymlinkSupport {
    # 7-Zip 21+ extracts symlinks from LLVM's source archive. Windows must
    # allow symlink creation when -DownloadSource is selected.
    $Banner = (& 7z 2>&1 | Select-Object -First 2) -join ' '
    if ($Banner -notmatch '7-Zip\s+(\d+)\.' -or [int]$Matches[1] -lt 21) {
        return
    }

    $LinkPath = Join-Path ([IO.Path]::GetTempPath()) ("llvm-release-" + [guid]::NewGuid())
    try {
        New-Item -ItemType SymbolicLink -Path $LinkPath -Target $PWD.Path -ErrorAction Stop | Out-Null
    } catch {
        throw "7-Zip 21+ needs permission to create symlinks when extracting the source archive. Run elevated, enable Developer Mode, or use 7-Zip 20.x."
    } finally {
        Remove-Item -LiteralPath $LinkPath -Force -ErrorAction SilentlyContinue
    }
}

#===============================================================================
# Prerequisite installation (for fresh VMs)
#===============================================================================

function Test-IsElevated {
    $Identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $Principal = [Security.Principal.WindowsPrincipal]::new($Identity)
    return $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Update-PathAfterPrerequisites {
    # The elevated installer runs in a separate process, so add the machine
    # and user PATH entries after it exits. Keep the session's entries, such
    # as a Visual Studio developer prompt's, first and in their order.
    $Entries = @($env:PATH -split ';' | Where-Object { $_ })
    $Known = @{}
    foreach ($Entry in $Entries) { $Known[$Entry.TrimEnd('\')] = $true }
    $MachinePath = [Environment]::GetEnvironmentVariable('PATH', 'Machine')
    $UserPath = [Environment]::GetEnvironmentVariable('PATH', 'User')
    foreach ($Entry in ("$MachinePath;$UserPath" -split ';')) {
        # Hashtable keys ignore case.
        if ($Entry -and -not $Known.ContainsKey($Entry.TrimEnd('\'))) {
            $Known[$Entry.TrimEnd('\')] = $true
            $Entries += $Entry
        }
    }
    $env:PATH = $Entries -join ';'
}

function Invoke-ElevatedPrerequisiteInstallation {
    $ReleaseRoot = $script:ReleaseScriptRoot.Replace("'", "''")
    $CommonPath = (Join-Path $script:ReleaseScriptRoot 'windows\Common.ps1').Replace("'", "''")
    $PrerequisitesPath = (Join-Path $script:ReleaseScriptRoot 'windows\Prerequisites.ps1').Replace("'", "''")
    $ToolchainPath = (Join-Path $script:ReleaseScriptRoot 'windows\Toolchain.ps1').Replace("'", "''")
    $BuildArch = $script:BuildArch.Replace("'", "''")
    $MinimumCMakeVersion = $script:MinimumCMakeVersion.ToString()
    $ForceMSVCValue = if ($ForceMSVC) { '$true' } else { '$false' }
    $UnattendedValue = if ($Unattended) { '$true' } else { '$false' }

    # Keep the elevated window open so the user can review the result.
    $PauseCommand = if (-not $Unattended) {
        "Read-Host 'Press Enter to close this window' | Out-Null"
    } else {
        ''
    }
    $WorkerCommand = @"
Set-StrictMode -Version Latest
`$ErrorActionPreference = 'Stop'
`$script:ReleaseScriptRoot = '$ReleaseRoot'
`$script:MinimumCMakeVersion = [version]'$MinimumCMakeVersion'
`$script:BuildArch = '$BuildArch'
`$ForceMSVC = $ForceMSVCValue
`$Unattended = $UnattendedValue
. '$CommonPath'
. '$PrerequisitesPath'
. '$ToolchainPath'

`$ExitCode = 0
try {
    Install-Prerequisites
} catch {
    Write-Host "Prerequisite installation failed:" -ForegroundColor Red
    Write-Host (`$_ | Out-String) -ForegroundColor Red
    `$ExitCode = 1
}
$PauseCommand
exit `$ExitCode
"@
    $EncodedCommand = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($WorkerCommand))

    Write-SubStep 'Requesting administrator access to install prerequisites...'
    try {
        $Process = Start-Process -FilePath (Join-Path $PSHOME 'pwsh.exe') `
            -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', $EncodedCommand) `
            -Verb RunAs -Wait -PassThru
    } catch {
        throw "Could not start elevated prerequisite installation: $_"
    }
    if ($Process.ExitCode -ne 0) {
        throw "Elevated prerequisite installation failed (exit code $($Process.ExitCode))."
    }
}

function Find-WingetExecutable {
    $Candidates = @()
    $Winget = Get-Command winget -CommandType Application -ErrorAction SilentlyContinue
    if ($Winget) { $Candidates += $Winget.Source }
    if ($env:LOCALAPPDATA) {
        $Candidates += Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps\winget.exe'
    }

    # On fresh Windows Server images the App Installer alias may be absent
    # from the elevated PATH. Discover the installed package directly too.
    try {
        $Packages = @(Get-AppxPackage -AllUsers -Name Microsoft.DesktopAppInstaller -ErrorAction Stop)
        # Version is a string; compare it as a version so 1.29 sorts after 1.9.
        foreach ($Package in ($Packages | Sort-Object { [version]$_.Version } -Descending)) {
            if ($Package.InstallLocation) {
                $Candidates += Join-Path $Package.InstallLocation 'winget.exe'
            }
        }
    } catch {
        # Appx discovery is not available on every Windows image.
    }

    foreach ($Candidate in ($Candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { continue }
        try {
            & $Candidate --version *> $null
            if ($LASTEXITCODE -eq 0) { return $Candidate }
        } catch {
            # Try the next location.
        }
    }
    throw "winget cannot run in the elevated shell. Checked: $($Candidates -join ', '). Ensure App Installer is available to the account used by UAC."
}

function Install-Prerequisites {
    if (-not (Test-IsElevated)) {
        if ($Unattended) {
            throw "Unattended prerequisite installation requires administrator privileges. Start an elevated shell before using -Unattended -InstallPrerequisites."
        }
        Invoke-ElevatedPrerequisiteInstallation
        Update-PathAfterPrerequisites
        if (-not (Find-CMakeExecutable)) {
            throw "CMake $($script:MinimumCMakeVersion) or newer could not be found after prerequisite installation."
        }
        Install-PythonPsutil
        return
    }

    Write-Step "Installing prerequisites"

    $WingetPath = Find-WingetExecutable

    foreach ($Tool in $script:Prerequisites) {
        if ($Tool['UnlessForceMSVC'] -and $ForceMSVC) { continue }
        $ExistingPath = & $Tool.Find
        if ($ExistingPath) {
            Write-SubStep "$($Tool.Name) is already installed: $ExistingPath"
            continue
        }

        $InstallArgs = @('install', '--id', $Tool.WingetId)
        $VersionLabel = ''
        if ($Tool['Version']) {
            $InstallArgs += @('--version', $Tool.Version)
            $VersionLabel = " $($Tool.Version)"
        }
        $InstallArgs += @('--accept-package-agreements', '--accept-source-agreements', '--silent')
        if ($Tool['Arguments']) { $InstallArgs += $Tool.Arguments }
        Write-SubStep "Installing $($Tool.Name) ($($Tool.WingetId)$VersionLabel)..."
        & $WingetPath @InstallArgs
        $InstallExitCode = $LASTEXITCODE
        if ($InstallExitCode -ne 0 -and $Tool['Verify'] -ne 'Lenient') {
            throw "Failed to install $($Tool.Name) via winget (exit code $InstallExitCode)."
        }
        if (-not $Tool['Verify']) { continue }
        $ToolPath = & $Tool.Find
        if (-not $ToolPath) {
            throw "$($Tool.Name) installation finished (winget exit code $InstallExitCode), but $($Tool.Name) could not be found or run."
        }
        if ($InstallExitCode -ne 0) {
            Write-Warning "winget exited with code $InstallExitCode, but $($Tool.Name) is usable at $ToolPath. Continuing."
        }
        Write-SubStep "$($Tool.Name) verified: $ToolPath"
    }

    # Visual Studio Build Tools - special handling
    Install-VisualStudio -WingetPath $WingetPath

    # Get-MissingPrerequisites will add non-standard paths such as GnuWin32.
    Update-PathAfterPrerequisites
    if (-not (Find-CMakeExecutable)) {
        throw "CMake $($script:MinimumCMakeVersion) or newer could not be found after prerequisite installation."
    }
    Install-PythonPsutil
}

function Install-VisualStudio {
    param([Parameter(Mandatory)][string]$WingetPath)

    # Components required by LLVM:
    #   - VCTools workload: core C++ compiler, linker, libs
    #   - ATL: required by llvm/include/llvm/DebugInfo/PDB/DIA/DIASupport.h (<atlbase.h>)
    #   - DIA SDK: PDB debug info reader, checked by cmake/config-ix.cmake (LLVM_ENABLE_DIA_SDK)
    #     The DIA SDK is part of the "Visual Studio C++ core features" component.
    #
    # Component IDs reference:
    #   https://learn.microsoft.com/en-us/visualstudio/install/workload-component-id-vs-build-tools

    $RequiredComponents = @(
        "Microsoft.VisualStudio.Workload.VCTools"
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
        "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
        "Microsoft.VisualStudio.Component.VC.ATL"
        "Microsoft.VisualStudio.Component.VC.ATL.ARM64"
        "Microsoft.VisualStudio.Component.VC.DiagnosticTools"  # includes DIA SDK
        # The latest Windows SDK is included automatically via --includeRecommended
    )

    $InstallPath = Get-VisualStudioInstallPath
    if ($InstallPath) {
        Write-SubStep "Visual Studio already installed: $InstallPath"
        Write-SubStep "Ensuring required components are installed..."
        # setup.exe modify does not accept --wait; wait for the process
        # from PowerShell instead.
        $AddArgs = @()
        foreach ($Component in $RequiredComponents) {
            $AddArgs += '--add'
            $AddArgs += $Component
        }
        $Installer = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\setup.exe"
        if (-not (Test-Path -LiteralPath $Installer -PathType Leaf)) {
            throw "Visual Studio Installer not found: $Installer"
        }
        $InstallArgs = @('modify', '--installPath', "`"$InstallPath`"") +
            $AddArgs + @('--includeRecommended', '--passive', '--norestart')
        $Process = Start-Process -FilePath $Installer -ArgumentList $InstallArgs -Wait -PassThru
        if ($Process.ExitCode -eq 3010) {
            throw 'Visual Studio components were installed, but Windows must be restarted before building.'
        }
        if ($Process.ExitCode -ne 0) {
            throw "Failed to modify Visual Studio installation (exit code $($Process.ExitCode))."
        }
        return
    }

    Write-SubStep "Installing Visual Studio Build Tools 2026..."
    $AddArgs = ($RequiredComponents | ForEach-Object { "--add $_" }) -join ' '
    # This id has no year and is the 2026 release; the 2022 one is
    # Microsoft.VisualStudio.2022.BuildTools.
    & $WingetPath install --id Microsoft.VisualStudio.BuildTools --exact --source winget `
        --accept-package-agreements --accept-source-agreements --silent `
        --override "$AddArgs --includeRecommended --passive --norestart --wait"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install Visual Studio Build Tools (winget exit code $LASTEXITCODE)."
    }
}

