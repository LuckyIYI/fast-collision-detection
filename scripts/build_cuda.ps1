param(
    [string]$Arch = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$OutDir = Join-Path $Root ".build\cuda"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Locate MSVC vcvars64.bat if cl.exe is not already on PATH
$VcVars = ""
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $Candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($c in $Candidates) {
        if (Test-Path $c) { $VcVars = $c; break }
    }
    if (-not $VcVars) {
        throw "cl.exe not found on PATH and no VS 2022 vcvars64.bat located."
    }
}

# Build multi-arch flags covering all detected local GPUs unless -Arch is specified
$GencodeArgs = ""
if ($Arch) {
    $GencodeArgs = "-arch=$Arch"
} else {
    $Caps = & nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null
    $Unique = @()
    foreach ($line in $Caps) {
        $cc = ($line -replace '[\.\s]', '')
        if ($cc -and ($Unique -notcontains $cc)) { $Unique += $cc }
    }
    if ($Unique.Count -gt 0) {
        $Parts = @()
        foreach ($cc in $Unique) {
            $Parts += "-gencode=arch=compute_${cc},code=sm_${cc}"
        }
        $GencodeArgs = ($Parts -join " ")
    } else {
        $GencodeArgs = "-arch=native"
    }
}

$DllPath = Join-Path $OutDir "FastCollisionCUDA.dll"
$LibPath = Join-Path $OutDir "FastCollisionCUDA.lib"
$ExePath = Join-Path $OutDir "fcd-bench-cuda.exe"

Write-Host "Building CUDA backend ($GencodeArgs) -> $OutDir ..."

$CmdParts = @()
if ($VcVars) {
    $CmdParts += "call `"$VcVars`" >nul"
}
$CmdParts += "cd /d `"$Root`""
$CmdParts += "nvcc -std=c++17 -O3 --use_fast_math $GencodeArgs --cudart shared -allow-unsupported-compiler -Xcompiler `"/O2 /MD /EHsc`" -Xlinker `"/DEF:cuda/src/fast_collision_cuda.def`" -Iinclude -Icuda/include -Icore/include -Icore/src -ISources/FastCollision/Resources -Icuda/src -shared core/src/collision_mesh.cpp core/src/fcd_core.cpp core/src/meshlet_build.cpp cuda/src/st_knn.cu cuda/src/bvh8.cu cuda/src/grid_hash.cu cuda/src/meshlet_knn.cu cuda/src/directed_vt.cu cuda/src/fast_collision_engine.cu -o `"$DllPath`""
$CmdParts += "nvcc -std=c++17 -O3 --cudart shared -Wno-deprecated-gpu-targets -allow-unsupported-compiler -Xcompiler `"/O2 /MD /EHsc`" -Iinclude -Icuda/include -Icore/include -Icore/src -Icuda/src -Icuda/bench cuda/bench/main.cpp core/src/collision_mesh.cpp `"$LibPath`" -o `"$ExePath`""

$FullCmd = ($CmdParts -join " && ")
cmd.exe /c $FullCmd
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
if (-not (Test-Path $DllPath) -or -not (Test-Path $ExePath)) {
    throw "Build did not produce expected artifacts in $OutDir"
}

Write-Host "Built:"
Write-Host "  $DllPath"
Write-Host "  $ExePath"
