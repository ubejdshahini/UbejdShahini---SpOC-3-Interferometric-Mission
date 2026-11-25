param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Results = Join-Path $Root 'results'
$Python = 'python'
$Minutes = if ($DryRun) { 0.5 } else { 90 }
$RunName = if ($DryRun) { 'halo_v2_dryrun' } else { 'halo_v2' }
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
$procs = @{}
foreach ($seed in 0..4) {
    $args = @((Join-Path $Results 'search_halo_v2.py'), '--seed', "$seed", '--minutes', "$Minutes", '--runname', $RunName, '--checkpoint-sec', '300')
    if ($seed -eq 4) { $args += '--tiebreak' }
    if ($seed -in 0,1 -and -not $DryRun) {
        $cp = Get-ChildItem $Results -Filter "halo_halo30_seed${seed}_best_*.npz" | ForEach-Object {
            $z = & $Python -c "import numpy as n,sys; z=n.load(sys.argv[1]); print(int(z['score']*-1681))" $_.FullName
            [pscustomobject]@{Path=$_.FullName;Cells=[int]$z}
        } | Sort-Object Cells -Descending | Select-Object -First 1
        if (-not $cp) { throw "No checkpoint for seed $seed" }
        $args += @('--start-npz', $cp.Path)
    }
    $log = Join-Path $Results "halo_v2_log_seed$seed.txt"
    $procs[$seed] = Start-Process -FilePath $Python -ArgumentList $args -WorkingDirectory $Root -RedirectStandardOutput $log -RedirectStandardError (Join-Path $Results "halo_v2_err_seed$seed.txt") -WindowStyle Hidden -PassThru
}
if ($DryRun) {
    Start-Sleep -Seconds 30
    foreach ($p in $procs.Values) { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force } }
    Write-Host 'Dry run launched five workers and stopped them after 30 seconds.'
    exit 0
}
$lastBest = @{}; $lastImprove = @{}; foreach ($s in 0..4) {$lastImprove[$s]=[DateTime]::UtcNow}
while (($procs.Values | Where-Object { -not $_.HasExited }).Count -gt 0) {
    Start-Sleep -Seconds 60
    $now=[DateTime]::UtcNow
    foreach ($s in 0..4) {
        $log=Join-Path $Results "halo_v2_log_seed$s.txt"
        if (Test-Path $log) {
            $line=Get-Content $log -Tail 1
            if ($line -match 'best=([-0-9.]+)') {
                $v=[double]$Matches[1]
                if (-not $lastBest.ContainsKey($s) -or $v -lt $lastBest[$s]) {$lastBest[$s]=$v;$lastImprove[$s]=$now}
            }
        }
    }
    if ((0..4 | Where-Object {($now-$lastImprove[$_]).TotalMinutes -lt 20}).Count -eq 0) {
        foreach ($p in $procs.Values) { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force } }
        Add-Content (Join-Path $Results 'halo_v2_flatstop.txt') "Flat-stop at $($now.ToString('o'))"
        break
    }
}
