# Visual Studio, Python, and SWIG setup for Windows release builds.

function Get-VisualStudioInstallPath {
    <#
    .SYNOPSIS
        Returns the path of the newest Visual Studio installation that has the
        C++ tools for the build architecture, else of the newest installation,
        else $null.
    #>

    $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $VsWhere)) {
        return $null
    }
    $ToolsComponent = if ($script:BuildArch -eq 'arm64') {
        'Microsoft.VisualStudio.Component.VC.Tools.ARM64'
    } else {
        'Microsoft.VisualStudio.Component.VC.Tools.x86.x64'
    }
    $VsInstall = @(& $VsWhere -nologo -latest -products '*' -requires $ToolsComponent -property installationPath) |
        Select-Object -First 1
    if (-not $VsInstall) {
        # An installation without the C++ tools is still the one to add them to.
        # -all also lists an installation that is waiting for a restart.
        $VsInstall = @(& $VsWhere -nologo -latest -products '*' -all -property installationPath) |
            Select-Object -First 1
    }
    if (-not $VsInstall) {
        return $null
    }
    return $VsInstall
}

function Find-VisualStudio {
    <#
    .SYNOPSIS
        Finds the Visual Studio installation and returns the path to VsDevCmd.bat.
    #>

    if ($env:VSINSTALLDIR) {
        Write-SubStep "Using enabled Visual Studio installation: $env:VSINSTALLDIR"
        $VsInstall = $env:VSINSTALLDIR
    } else {
        $VsInstall = Get-VisualStudioInstallPath
        if (-not $VsInstall) {
            throw ("Cannot find any Visual Studio installation. " +
                "Run the script with -InstallPrerequisites to install Visual Studio Build Tools 2026.")
        }
        Write-SubStep "Detected Visual Studio: $VsInstall"
    }

    $VsDevCmd = Join-Path $VsInstall 'Common7' 'Tools' 'VsDevCmd.bat'
    if (-not (Test-Path $VsDevCmd)) {
        throw "Cannot find VsDevCmd.bat at: $VsDevCmd"
    }
    return $VsDevCmd
}

function Enter-VsDevEnvironment {
    <#
    .SYNOPSIS
        Sources VsDevCmd.bat and imports the resulting environment variables into PowerShell.
    #>
    param(
        [Parameter(Mandatory)]
        [string]$VsDevCmd,
        [Parameter(Mandatory)]
        [string]$Arch
    )
    Write-SubStep "Setting up VS developer environment for $Arch..."
    # Run VsDevCmd.bat in a cmd subprocess and capture the resulting environment
    $EnvBlock = cmd /c "`"$VsDevCmd`" -arch=$Arch -no_logo && set" 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "VsDevCmd.bat failed for $Arch (exit code $LASTEXITCODE)."
    }
    # Reimport the environment variables from the previous command into the current shell.
    foreach ($Line in $EnvBlock) {
        if ($Line -match '^([^=]+)=(.*)$') {
            [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process")
        }
    }
}

function Use-DiaSdkRuntime {
    param([Parameter(Mandatory)][string]$Arch)

    if (-not $env:VSINSTALLDIR) {
        throw 'VsDevCmd did not set VSINSTALLDIR; cannot locate the DIA SDK runtime.'
    }
    # LLVM loads msdia140.dll by name when COM registration is unavailable.
    # Put the target architecture's DLL before other copies on PATH so an x86
    # DLL cannot be loaded by the x64 or arm64 test tools.
    $DiaBin = Join-Path $env:VSINSTALLDIR "DIA SDK\bin\$Arch"
    $DiaDll = Join-Path $DiaBin 'msdia140.dll'
    if (-not (Test-Path -LiteralPath $DiaDll -PathType Leaf)) {
        throw "DIA runtime not found: $DiaDll. Install the Visual Studio Diagnostic Tools component."
    }
    Add-PathFirst $DiaBin
    Write-SubStep "Using DIA runtime: $DiaDll"
}

#===============================================================================
# Python setup
#===============================================================================

function Test-PythonPsutil {
    param([Parameter(Mandatory)][string]$PythonExecutable)

    try {
        # Lit clears PYTHONPATH and disables the user site. -I performs the
        # same checks and also avoids accidentally importing from the source tree.
        & $PythonExecutable -I -c 'import psutil' *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

function Install-PythonPsutil {
    $PythonExecutable = Find-Python
    if (-not $PythonExecutable) {
        throw 'Python was installed, but its executable could not be found to install psutil.'
    }
    if (Test-PythonPsutil -PythonExecutable $PythonExecutable) {
        Write-SubStep "Python psutil is already installed: $PythonExecutable"
        return
    }

    Write-SubStep "Installing Python psutil into $PythonExecutable..."
    & $PythonExecutable -I -m pip --version *> $null
    if ($LASTEXITCODE -ne 0) {
        & $PythonExecutable -I -m ensurepip --upgrade
        if ($LASTEXITCODE -ne 0) {
            throw "Could not bootstrap pip for $PythonExecutable."
        }
    }
    & $PythonExecutable -I -m pip install --disable-pip-version-check --no-input psutil
    if ($LASTEXITCODE -ne 0 -or -not (Test-PythonPsutil -PythonExecutable $PythonExecutable)) {
        throw "Could not install psutil into $PythonExecutable. Lit requires it for test timeouts."
    }
    Write-SubStep "Python psutil verified: $PythonExecutable"
}

function Test-PythonIsArm64 {
    param([Parameter(Mandatory)][string]$PythonExecutable)

    try {
        $Machine = & $PythonExecutable -c 'import platform; print(platform.machine())'
        return $LASTEXITCODE -eq 0 -and ([string]$Machine).Trim() -eq 'ARM64'
    } catch {
        return $false
    }
}

function Find-Python {
    <#
    .SYNOPSIS
        Returns the python.exe of the installation behind the Python found on
        PATH, or $null. LLDB embeds this Python, so an ARM64 build needs an
        ARM64 one.
    #>
    # Windows may expose a python.exe App Execution Alias that is not an
    # installed interpreter; it fails the probe.
    $Python = Find-Executable python -Probe '--version'
    if (-not $Python) {
        return $null
    }

    # Python Manager and winget can put only a shim in PATH. CMake needs the
    # actual installation directory, which sys.exec_prefix reports.
    $Prefix = & $Python -c 'import sys; print(sys.exec_prefix)'
    if ($LASTEXITCODE -ne 0 -or -not $Prefix) {
        return $null
    }
    $PythonExecutable = Join-Path ([string]$Prefix).Trim() 'python.exe'
    if (-not (Test-Path -LiteralPath $PythonExecutable -PathType Leaf)) {
        return $null
    }

    if ($script:BuildArch -eq 'arm64' -and
        -not (Test-PythonIsArm64 -PythonExecutable $PythonExecutable)) {
        Write-SubStep ("Ignoring $PythonExecutable, which is not an ARM64 Python. " +
            'An ARM64 build needs an ARM64 Python first on PATH, for LLDB.')
        return $null
    }
    return $PythonExecutable
}

function Use-Python {
    <#
    .SYNOPSIS
        Puts the Python that Find-Python returns first on PATH, and sets
        PYTHONHOME to its installation directory for the LLDB configuration.
    #>
    $PythonHome = Split-Path -Parent (Find-Python)
    Invoke-NativeCommand (Join-Path $PythonHome 'python.exe') --version | Out-Host
    $env:PYTHONHOME = $PythonHome
    Add-PathFirst $PythonHome
    Write-SubStep "Using Python from: $PythonHome"
}

#===============================================================================
# SWIG setup
#===============================================================================

function Find-Swig {
    <#
    .SYNOPSIS
        Locates SWIG's real executable and library directory.
    #>
    $Command = Get-Command swig.exe -CommandType Application -ErrorAction Stop
    $Executable = $Command.Source
    $Item = Get-Item -LiteralPath $Executable -ErrorAction Stop

    # WinGet can put a symlink to swig.exe in PATH. SWIG may look for its
    # library beside that link rather than beside the installed executable.
    $LinkType = $Item.PSObject.Properties['LinkType']
    if ($LinkType -and $LinkType.Value -eq 'SymbolicLink') {
        $TargetProperty = $Item.PSObject.Properties['Target']
        $Target = if ($TargetProperty) { $TargetProperty.Value } else { $null }
        if ($Target -is [array]) { $Target = $Target[0] }
        if (-not $Target) {
            throw "Cannot resolve SWIG symlink: $Executable"
        }
        if (-not [IO.Path]::IsPathRooted($Target)) {
            $Target = Join-Path $Item.DirectoryName $Target
        }
        $Executable = (Resolve-Path -LiteralPath $Target -ErrorAction Stop).Path
    }

    $ReportedLibDir = Invoke-NativeCommand $Executable -swiglib
    if ($ReportedLibDir -is [array]) { $ReportedLibDir = $ReportedLibDir[-1] }
    $LibDir = ([string]$ReportedLibDir).Trim()
    if (-not $LibDir -or -not (Test-Path -LiteralPath (Join-Path $LibDir 'swig.swg') -PathType Leaf)) {
        $LibDir = Join-Path (Split-Path -Parent $Executable) 'Lib'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $LibDir 'swig.swg') -PathType Leaf)) {
        throw "SWIG library swig.swg was not found for $Executable. Check the SWIG installation."
    }

    Write-SubStep "Using SWIG: $Executable (library: $LibDir)"
    return @{ Executable = $Executable; LibraryDirectory = $LibDir }
}

