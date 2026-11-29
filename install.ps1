# DappsQL Windows installer (PowerShell 5.1+ / PowerShell 7+)
# Usage:
#   irm https://raw.githubusercontent.com/daffa-aditya-p/dappsql/main/install.ps1 | iex
#   .\install.ps1 -Version v0.3.0
#   .\install.ps1 -FromSource
#   .\install.ps1 -Uninstall

[CmdletBinding()]
param(
    [string]$Dir = $env:DAPPSQL_INSTALL_DIR,
    [string]$Version = $(if ($env:DAPPSQL_VERSION) { $env:DAPPSQL_VERSION } else { "latest" }),
    [string]$Repo = $(if ($env:DAPPSQL_REPO) { $env:DAPPSQL_REPO } else { "daffa-aditya-p/dappsql" }),
    [string]$LocalSrc = $env:DAPPSQL_LOCAL_SRC,
    [switch]$FromSource,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$MinRustMinor = 88

if ($env:DAPPSQL_FROM_SOURCE -eq "1") { $FromSource = $true }
if ($env:DAPPSQL_UNINSTALL -eq "1") { $Uninstall = $true }

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.ServicePointManager]::SecurityProtocol
} catch {
    # PowerShell 7+ manages TLS automatically
}

function Write-Log([string]$Message) {
    Write-Host "[dappsql] $Message"
}

function Fail([string]$Message) {
    throw "[dappsql] error: $Message"
}

if ([string]::IsNullOrWhiteSpace($Dir)) {
    $Dir = Join-Path $env:LOCALAPPDATA "dappsql\bin"
}
$TargetBin = Join-Path $Dir "dappsql.exe"

function Remove-FromUserPath([string]$Entry) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ([string]::IsNullOrWhiteSpace($userPath)) { return }
    $normalized = $Entry.TrimEnd('\')
    $parts = $userPath.Split(';') | Where-Object {
        -not [string]::IsNullOrWhiteSpace($_) -and ($_.TrimEnd('\') -ine $normalized)
    }
    [Environment]::SetEnvironmentVariable("Path", ($parts -join ';'), "User")
}

function Add-ToUserPath([string]$Entry) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $normalized = $Entry.TrimEnd('\')
    $parts = @()
    if (-not [string]::IsNullOrWhiteSpace($userPath)) {
        $parts = $userPath.Split(';') | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    }
    $alreadyPresent = $false
    foreach ($p in $parts) {
        if ($p.TrimEnd('\') -ieq $normalized) {
            $alreadyPresent = $true
            break
        }
    }
    if (-not $alreadyPresent) {
        $newPath = if ($parts.Count -gt 0) { ($parts -join ';') + ";" + $Entry } else { $Entry }
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        Write-Log "added $Entry to user PATH"
    }
    if (($env:Path -split ';') -notcontains $Entry) {
        $env:Path = "$Entry;$env:Path"
    }
}

if ($Uninstall) {
    if (Test-Path $TargetBin) {
        Remove-Item -Force $TargetBin
        Write-Log "removed $TargetBin"
    } else {
        Write-Log "dappsql is not installed at $TargetBin"
    }
    Remove-FromUserPath $Dir
    return
}

function Get-TargetTriple {
    $arch = $null
    try {
        $arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
    } catch {
        $arch = $env:PROCESSOR_ARCHITECTURE
    }
    switch ($arch.ToUpperInvariant()) {
        "X64"   { return "x86_64-pc-windows-msvc" }
        "AMD64" { return "x86_64-pc-windows-msvc" }
        "ARM64" { return "aarch64-pc-windows-msvc" }
        default { Fail "unsupported Windows architecture: $arch" }
    }
}

function Install-Binary([string]$SourceBin) {
    if (-not (Test-Path $SourceBin)) {
        Fail "binary not found at $SourceBin"
    }
    if (-not (Test-Path $Dir)) {
        New-Item -ItemType Directory -Path $Dir -Force | Out-Null
    }
    $tmpDest = "$TargetBin.tmp.$PID"
    Copy-Item -Path $SourceBin -Destination $tmpDest -Force
    Move-Item -Path $tmpDest -Destination $TargetBin -Force
}

function Resolve-LatestTag {
    # Prefer web redirect (/releases/latest -> /releases/tag/<tag>) to avoid GitHub API 60/hr IP rate limits.
    try {
        $req = [System.Net.HttpWebRequest]::Create("https://github.com/$Repo/releases/latest")
        $req.Method = "HEAD"
        $req.AllowAutoRedirect = $false
        $req.UserAgent = "dappsql-installer"
        $req.Timeout = 10000
        $resp = $req.GetResponse()
        try {
            $loc = $resp.Headers["Location"]
            if ($loc -and ($loc -match "/releases/tag/([^/?#]+)")) {
                return $Matches[1]
            }
        } finally {
            $resp.Close()
        }
    } catch [System.Net.WebException] {
        $resp = $_.Exception.Response
        if ($resp) {
            try {
                $loc = $resp.Headers["Location"]
                if ($loc -and ($loc -match "/releases/tag/([^/?#]+)")) {
                    return $Matches[1]
                }
            } finally {
                $resp.Close()
            }
        }
    } catch {
        # Fall through to REST API
    }

    try {
        $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "dappsql-installer" }
        if (-not [string]::IsNullOrWhiteSpace($release.tag_name)) {
            return $release.tag_name
        }
    } catch {
        return $null
    }
    return $null
}

function Try-Prebuilt([string]$Target, [string]$TmpDir) {
    $tag = $Version
    if ($tag -eq "latest") {
        $tag = Resolve-LatestTag
        if ([string]::IsNullOrWhiteSpace($tag)) {
            return $false
        }
    }

    $archive = "dappsql-$tag-$Target.zip"
    $baseUrl = "https://github.com/$Repo/releases/download/$tag"
    $archivePath = Join-Path $TmpDir $archive
    $sumsPath = Join-Path $TmpDir "SHA256SUMS"

    Write-Log "checking prebuilt release $tag ($Target)"
    try {
        Invoke-WebRequest -Uri "$baseUrl/$archive" -OutFile $archivePath -UseBasicParsing
    } catch {
        return $false
    }

    $hasSums = $false
    try {
        Invoke-WebRequest -Uri "$baseUrl/SHA256SUMS" -OutFile $sumsPath -UseBasicParsing
        $hasSums = $true
    } catch {
        $hasSums = $false
    }

    if ($hasSums) {
        $expected = $null
        foreach ($line in (Get-Content $sumsPath)) {
            if ($line -match "^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$") {
                if ($Matches[2] -eq $archive) {
                    $expected = $Matches[1].ToLowerInvariant()
                    break
                }
            }
        }
        if ($expected) {
            $actual = (Get-FileHash -Path $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actual -ne $expected) {
                Fail "SHA256 checksum mismatch for $archive (expected $expected, got $actual)"
            }
            Write-Log "checksum verified ($archive)"
        }
    }

    $extractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $archivePath -DestinationPath $extractDir -Force
    $exe = Get-ChildItem -Path $extractDir -Filter "dappsql.exe" -Recurse | Select-Object -First 1
    if (-not $exe) {
        Fail "release archive did not contain dappsql.exe"
    }
    Install-Binary $exe.FullName
    return $true
}

function Test-RustToolchain {
    $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
    if ((Test-Path $cargoBin) -and (($env:Path -split ';') -notcontains $cargoBin)) {
        $env:Path = "$cargoBin;$env:Path"
    }

    if (-not (Get-Command cargo -ErrorAction SilentlyContinue) -or -not (Get-Command rustc -ErrorAction SilentlyContinue)) {
        Fail "Rust toolchain (rustc 1.$MinRustMinor+) is required to build from source. Install via https://rustup.rs/ or 'winget install Rustlang.Rustup'."
    }

    $verLine = (& rustc --version)
    if ($verLine -match "rustc\s+(\d+)\.(\d+)\.") {
        $major = [int]$Matches[1]
        $minor = [int]$Matches[2]
        if ($major -lt 1 -or ($major -eq 1 -and $minor -lt $MinRustMinor)) {
            Fail "rustc $major.$minor is too old; DappsQL requires Rust Edition 2024 (rustc 1.$MinRustMinor+). Run 'rustup update stable'."
        }
    }
}

function Build-FromSource([string]$TmpDir) {
    Test-RustToolchain

    if (-not [string]::IsNullOrWhiteSpace($LocalSrc)) {
        if (-not (Test-Path (Join-Path $LocalSrc "Cargo.toml"))) {
            Fail "no Cargo.toml found in $LocalSrc"
        }
        $srcDir = $LocalSrc
        Write-Log "building from local source ($srcDir)"
    } else {
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            Fail "git is required to build from source (install via 'winget install Git.Git')"
        }
        $srcDir = Join-Path $TmpDir "src"
        $repoUrl = "https://github.com/$Repo.git"
        if ($Version -ne "latest") {
            Write-Log "cloning $Repo ($Version)"
            & git clone --depth 1 --branch $Version $repoUrl $srcDir
        } else {
            Write-Log "cloning $Repo (main)"
            & git clone --depth 1 $repoUrl $srcDir
        }
        if ($LASTEXITCODE -ne 0) { Fail "git clone failed" }
    }

    Write-Log "compiling release binary (zero external crates, this takes ~20-40s)"
    Push-Location $srcDir
    try {
        & cargo build --release --bin dappsql
        if ($LASTEXITCODE -ne 0) { Fail "cargo build failed" }
    } finally {
        Pop-Location
    }

    Install-Binary (Join-Path $srcDir "target\release\dappsql.exe")
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("dappsql-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
    $Target = Get-TargetTriple
    Write-Log "detected platform: $Target"

    if ($FromSource -or (-not [string]::IsNullOrWhiteSpace($LocalSrc))) {
        Build-FromSource $TmpDir
    } else {
        if (-not (Try-Prebuilt $Target $TmpDir)) {
            Write-Log "no prebuilt release found for $Target; falling back to source build"
            Build-FromSource $TmpDir
        }
    }

    Add-ToUserPath $Dir
    $installedVer = & $TargetBin --version
    Write-Log "installed $installedVer -> $TargetBin"
    Write-Host ""
    Write-Log "quick start (open a new terminal if PATH was updated):"
    Write-Host "  dappsql info"
    Write-Host "  dappsql repl --data .\mydb"
    Write-Host "  dappsql serve --host 127.0.0.1 --port 5432 --data .\mydb"
} finally {
    if (Test-Path $TmpDir) {
        Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
    }
}
