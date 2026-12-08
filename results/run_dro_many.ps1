param(
    [switch]$DryRun,
    [int]$DryRunSeconds = 30,
    [int]$DryRunWorkers = 2
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$searchScript = Join-Path $PSScriptRoot 'search_dro40_cont.py'
$realSummary = Join-Path $PSScriptRoot 'dro_many_summary.txt'
$workerCount = 5
$totalMinutes = 150
$seedMinutes = 35
$flatMinutes = 12

if ($env:CONDA_PREFIX) {
    $python = Join-Path $env:CONDA_PREFIX 'python.exe'
} else {
    $python = 'C:\Users\Admin\miniconda3\envs\spoc3\python.exe'
}
if (!(Test-Path -LiteralPath $python)) { throw "Python not found: $python" }
if (!(Test-Path -LiteralPath $searchScript)) { throw "Search script not found: $searchScript" }

$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

function Add-SummaryHeader([string]$Path) {
    if (!(Test-Path -LiteralPath $Path)) {
        [System.IO.File]::WriteAllText($Path, "seed best_score cells minutes`r`n")
    }
}

function Add-SummaryLine([string]$Path, [string]$Line) {
    [System.IO.File]::AppendAllText($Path, $Line + [Environment]::NewLine)
}

function Get-LastSearchLine([string]$LogPath) {
    if (!(Test-Path -LiteralPath $LogPath)) { return $null }
    $lines = Get-Content -LiteralPath $LogPath
    $matchable = $lines | Where-Object { $_ -match 'best=-?[0-9.]+.*cells=\d+' }
    if ($matchable) { return ($matchable | Select-Object -Last 1) }
    return $null
}

function Finish-Seed($Slot, [string]$SummaryPath, [string]$Reason) {
    $line = Get-LastSearchLine $Slot.LogPath
    $score = 'NA'; $cells = 'NA'
    if ($line) {
        $scoreMatch = [regex]::Match([string]$line, 'best=(-?[0-9.]+).*cells=(\d+)')
        if ($scoreMatch.Success) { $score = $scoreMatch.Groups[1].Value; $cells = $scoreMatch.Groups[2].Value }
    }
    $minutes = [math]::Round(((Get-Date) - $Slot.Started).TotalMinutes, 3)
    $summaryLine = "seed=$($Slot.Seed) best_score=$score cells=$cells minutes=$minutes"
    Add-SummaryLine $SummaryPath $summaryLine
    Write-Host "FINISHED $summaryLine reason=$Reason"
}

function Start-Seed([int]$Seed, [int]$StartIndex, [string]$SummaryPath, [bool]$IsDry) {
    if ($IsDry) {
        $logPath = Join-Path $PSScriptRoot "dro_many_dry_log_seed$Seed.txt"
        $stdoutPath = Join-Path $PSScriptRoot "dro_many_dry_stdout_seed$Seed.txt"
        $stderrPath = Join-Path $PSScriptRoot "dro_many_dry_stderr_seed$Seed.txt"
        $env:DRO_MANY_DRY_LOG = $logPath
        $dryCode = "import os,time; p=os.environ['DRO_MANY_DRY_LOG']; f=open(p,'a',buffering=1); f.write('DRY_START seed=$Seed\n'); f.flush(); os.fsync(f.fileno()); time.sleep(5); f.write('DRY_DONE seed=$Seed elapsed_min=0.08 best=-1.913741820345 cells=3217 last_improve_min=0\n'); f.flush(); os.fsync(f.fileno()); f.close()"
        $proc = Start-Process -FilePath $python -ArgumentList @('-c', ('"' + $dryCode + '"')) -WorkingDirectory $repoRoot -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru -WindowStyle Hidden
    } else {
        $logPath = Join-Path $PSScriptRoot "dro_many_log_seed$Seed.txt"
        $stdoutPath = Join-Path $PSScriptRoot "dro_many_stdout_seed$Seed.txt"
        $stderrPath = Join-Path $PSScriptRoot "dro_many_stderr_seed$Seed.txt"
        $args = @($searchScript, '--mode', 'worker', '--seed', "$Seed", '--minutes', "$seedMinutes", '--start', "$StartIndex", '--log', $logPath)
        # Small scales are exposed by the search CLI. The continuous/pool share is not,
        # so retain the search's default 50% mix.
        if ((($Seed - 100) % 2) -eq 1) { $args += '--small-scales' }
        $proc = Start-Process -FilePath $python -ArgumentList $args -WorkingDirectory $repoRoot -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru -WindowStyle Hidden
    }
    Write-Host "STARTED seed=$Seed pid=$($proc.Id) start_index=$StartIndex dry_run=$IsDry"
    return [pscustomobject]@{ Seed=$Seed; StartIndex=$StartIndex; Process=$proc; Started=(Get-Date); LogPath=$logPath; SummaryPath=$SummaryPath; Dry=$IsDry }
}

if ($DryRun) {
    if ($DryRunSeconds -lt 5 -or $DryRunWorkers -lt 1) { throw 'Dry-run requires at least 5 seconds and 1 worker.' }
    $summaryPath = Join-Path $PSScriptRoot 'dro_many_dry_summary.txt'
    $dryFiles = @($summaryPath)
    for ($i=0; $i -lt $DryRunWorkers; $i++) {
        $seed = 9900 + $i
        $dryFiles += (Join-Path $PSScriptRoot "dro_many_dry_log_seed$seed.txt")
        $dryFiles += (Join-Path $PSScriptRoot "dro_many_dry_stdout_seed$seed.txt")
        $dryFiles += (Join-Path $PSScriptRoot "dro_many_dry_stderr_seed$seed.txt")
    }
    foreach ($file in $dryFiles) { if (Test-Path -LiteralPath $file) { throw "Dry-run artifact already exists; refusing to overwrite: $file" } }
    Add-SummaryHeader $summaryPath
    $dryStarted = Get-Date
    $slots = @()
    for ($i=0; $i -lt $DryRunWorkers; $i++) { $slots += Start-Seed (9900+$i) ($i%5) $summaryPath $true }
    while (@($slots | Where-Object { !$_.Process.HasExited }).Count -gt 0) { Start-Sleep -Milliseconds 250 }
    foreach ($slot in $slots) { Finish-Seed $slot $summaryPath 'dry-run-complete' }
    $remaining = $DryRunSeconds - ((Get-Date)-$dryStarted).TotalSeconds
    if ($remaining -gt 0) { Start-Sleep -Seconds ([math]::Ceiling($remaining)) }
    $summaryRows = (Get-Content -LiteralPath $summaryPath | Select-Object -Skip 1).Count
    $logsOk = $true
    foreach ($i in 0..($DryRunWorkers-1)) {
        $p = Join-Path $PSScriptRoot "dro_many_dry_log_seed$((9900+$i)).txt"
        if (!(Test-Path -LiteralPath $p) -or !(Select-String -LiteralPath $p -Pattern 'DRY_DONE' -Quiet)) { $logsOk = $false }
    }
    if (!$logsOk -or $summaryRows -ne $DryRunWorkers) { throw "Dry-run failed: logs_ok=$logsOk summary_rows=$summaryRows expected=$DryRunWorkers" }
    Write-Host "DRY_RUN_OK elapsed_seconds=$([math]::Round(((Get-Date)-$dryStarted).TotalSeconds,1)) workers=$DryRunWorkers logs_ok=$logsOk summary_rows=$summaryRows"
    Write-Host "Dry-run artifacts are under results/dro_many_dry_* and may now be removed."
    exit 0
}

# Seed allocation starts at 100, skipping any seed previously recorded by this launcher
# or already present in its checkpoint namespace.
$usedSeeds = [System.Collections.Generic.HashSet[int]]::new()
foreach ($file in Get-ChildItem -LiteralPath $PSScriptRoot -File -Filter 'dro_many_log_seed*.txt') {
    if ($file.Name -match '^dro_many_log_seed(\d+)\.txt$') { [void]$usedSeeds.Add([int]$Matches[1]) }
}
foreach ($file in Get-ChildItem -LiteralPath $PSScriptRoot -File -Filter 'dro40_cont_seed*_best_*.npz') {
    if ($file.Name -match '^dro40_cont_seed(\d+)_best_') { [void]$usedSeeds.Add([int]$Matches[1]) }
}
if (Test-Path -LiteralPath $realSummary) {
    foreach ($line in Get-Content -LiteralPath $realSummary) {
        if ($line -match 'seed=(\d+)') { [void]$usedSeeds.Add([int]$Matches[1]) }
    }
}
$nextSeed = 100
function Get-NextFreshSeed {
    while ($usedSeeds.Contains($script:nextSeed)) { $script:nextSeed++ }
    $result = $script:nextSeed
    [void]$usedSeeds.Add($result)
    $script:nextSeed++
    return $result
}

Add-SummaryHeader $realSummary
$runStarted = Get-Date
$slots = @($null, $null, $null, $null, $null)
for ($i=0; $i -lt $workerCount; $i++) { $slots[$i] = Start-Seed (Get-NextFreshSeed) ($i%5) $realSummary $false }
$lastConsoleStatus = $runStarted
while (@($slots | Where-Object { $null -ne $_ }).Count -gt 0) {
    $now = Get-Date
    $runElapsed = ($now - $runStarted).TotalMinutes
    for ($i=0; $i -lt $workerCount; $i++) {
        $slot = $slots[$i]
        if ($null -eq $slot) { continue }
        if ($slot.Process.HasExited) {
            Finish-Seed $slot $realSummary 'seed-time-limit-or-complete'
            $slots[$i] = $null
            if (((Get-Date)-$runStarted).TotalMinutes -lt $totalMinutes) {
                $slots[$i] = Start-Seed (Get-NextFreshSeed) (($slot.StartIndex+1)%5) $realSummary $false
            }
            continue
        }
        $lastLine = Get-LastSearchLine $slot.LogPath
        if ($lastLine -and $lastLine -match 'last_improve_min=([0-9.]+)' -and [double]$Matches[1] -ge $flatMinutes) {
            Stop-Process -Id $slot.Process.Id -Force
            $slot.Process.WaitForExit()
            Finish-Seed $slot $realSummary "flat-$flatMinutes-minutes"
            $slots[$i] = $null
            if (((Get-Date)-$runStarted).TotalMinutes -lt $totalMinutes) {
                $slots[$i] = Start-Seed (Get-NextFreshSeed) (($slot.StartIndex+1)%5) $realSummary $false
            }
        }
    }
    if (((Get-Date)-$lastConsoleStatus).TotalMinutes -ge 1) {
        $live = @($slots | Where-Object { $null -ne $_ }).Count
        Write-Host "STATUS elapsed_min=$([math]::Round(((Get-Date)-$runStarted).TotalMinutes,1)) active_workers=$live next_seed=$nextSeed"
        $lastConsoleStatus = Get-Date
    }
    if (@($slots | Where-Object { $null -ne $_ }).Count -gt 0) { Start-Sleep -Seconds 5 }
}
Write-Host "DRO_MANY_FINISHED elapsed_min=$([math]::Round(((Get-Date)-$runStarted).TotalMinutes,1)) summary=$realSummary"
