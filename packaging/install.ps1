# Installs the newest WeightSwarm release for this user, after comparing it with its published checksum.
#
#   irm https://raw.githubusercontent.com/RebornBeat/WeightSwarm/main/packaging/install.ps1 | iex
#
# $env:WEIGHTSWARM_VERSION = "v0.1.0" chooses a version, $env:WEIGHTSWARM_BIN a folder.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$repo = "https://github.com/RebornBeat/WeightSwarm"
if (-not [Environment]::Is64BitOperatingSystem) { throw "WeightSwarm needs a 64-bit Windows" }
$target = "x86_64-pc-windows-msvc"
$bin = if ($env:WEIGHTSWARM_BIN) { $env:WEIGHTSWARM_BIN } else { Join-Path $env:LOCALAPPDATA "Programs\WeightSwarm" }
$version = $env:WEIGHTSWARM_VERSION
if (-not $version) {
    $version = (Invoke-RestMethod "https://api.github.com/repos/RebornBeat/WeightSwarm/releases/latest").tag_name
}
$name = "weightswarm-$version-$target"
$base = "$repo/releases/download/$version"
$tmp = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid())
New-Item -ItemType Directory $tmp | Out-Null
try {
    Write-Host "fetching    $name"
    Invoke-WebRequest "$base/$name.tar.gz" -OutFile "$tmp\$name.tar.gz" -UseBasicParsing
    Invoke-WebRequest "$base/SHA256SUMS" -OutFile "$tmp\SHA256SUMS" -UseBasicParsing
    $line = Get-Content "$tmp\SHA256SUMS" | Where-Object { ($_ -split "\s+\*?", 2)[1] -eq "$name.tar.gz" }
    $got = (Get-FileHash "$tmp\$name.tar.gz" -Algorithm SHA256).Hash
    if (-not $line -or ($line -split "\s+")[0] -ne $got) { throw "the file does not match its checksum; nothing was installed" }
    tar -xzf "$tmp\$name.tar.gz" -C $tmp
    New-Item -ItemType Directory -Force $bin | Out-Null
    Copy-Item "$tmp\$name\weightswarm.exe" $bin -Force
} finally {
    Remove-Item -Recurse -Force $tmp
}
$path = [Environment]::GetEnvironmentVariable("Path", "User")
if (($path -split ";") -notcontains $bin) {
    [Environment]::SetEnvironmentVariable("Path", "$path;$bin", "User")
    $env:Path += ";$bin"
    Write-Host "note        $bin was added to your PATH; other windows see it after a restart"
}
Write-Host "installed   $(& "$bin\weightswarm.exe" --version)"
Write-Host ""
Write-Host "  weightswarm doctor                              look at this machine"
Write-Host "  weightswarm node --gateway 127.0.0.1:7448       run a node that Ollama, llama.cpp and others can ask"
Write-Host ""
Write-Host "A node holds up to 20 GB for others and joins Pirate Face's torrents, whose peers see your address."
Write-Host "  weightswarm settings --hold 0 --torrents off    turns both off"
