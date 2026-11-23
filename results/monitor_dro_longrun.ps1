param([Parameter(Mandatory=$true)][string]$WorkerIds)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $MyInvocation.MyCommand.Path
$log=Join-Path $root 'search_log.txt'
$out=Join-Path $root 'longrun_monitor.log'
$ids=@($WorkerIds.Split(',') | ForEach-Object {[int]$_})
$started=Get-Date
$deadline=$started.AddMinutes(150)
$lastImprove=@{}; $best=@{}; $latest=@{}; $reported=@{}
foreach($seed in 0..4){$lastImprove[$seed]=$started; $best[$seed]=[double]::PositiveInfinity; $latest[$seed]=$null; $reported[$seed]=[double]::PositiveInfinity}
$nextReport=$started.AddMinutes(15)
"START $($started.ToString('o')) worker_ids=$WorkerIds" | Set-Content -Encoding UTF8 $out
while((Get-Date) -lt $deadline){
 if(Test-Path $log){
  foreach($line in [IO.File]::ReadLines($log)){
   if($line -notmatch 'group=(current|expanded)') { continue }
   if($line -notmatch '^(?<stamp>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) seed=(?<seed>\d+) group=(?<group>\w+) elapsed_min=(?<elapsed>[\d.]+) best=(?<best>-?[\d.]+) moves_per_sec=(?<rate>[\d.]+)') { continue }
   $seed=[int]$Matches.seed; if($seed -lt 0 -or $seed -gt 4){continue}
   $value=[double]::Parse($Matches.best,[Globalization.CultureInfo]::InvariantCulture)
   $row=[pscustomobject]@{stamp=$Matches.stamp;seed=$seed;group=$Matches.group;elapsed_min=[double]$Matches.elapsed;best=$value;rate=[double]$Matches.rate}
   if($value -lt $best[$seed]-1e-12){$best[$seed]=$value;$lastImprove[$seed]=[datetime]::ParseExact($Matches.stamp,'yyyy-MM-dd HH:mm:ss',[Globalization.CultureInfo]::InvariantCulture)}
   $latest[$seed]=$row
  }
 }
 $now=Get-Date
 if($now -ge $nextReport){
  $mins=($now-$started).TotalMinutes
  "REPORT elapsed_min=$([math]::Round($mins,1)) at=$($now.ToString('o'))" | Add-Content -Encoding UTF8 $out
  foreach($seed in 0..4){
   $row=$latest[$seed]
   if($null -eq $row){"seed=$seed status=no-log" | Add-Content -Encoding UTF8 $out; continue}
   $changed=if($row.best -lt $reported[$seed]-1e-12){'yes'}else{'no'}
   "seed=$seed group=$($row.group) best=$($row.best) moves_per_sec=$($row.rate) improved_since_previous_report=$changed last_improvement=$($lastImprove[$seed].ToString('o'))" | Add-Content -Encoding UTF8 $out
   $reported[$seed]=$row.best
  }
  $nextReport=$nextReport.AddMinutes(15)
 }
 $allFlat=$true; $allHave=$true
 foreach($seed in 0..4){if($null -eq $latest[$seed]){$allHave=$false}else{if(($now-$lastImprove[$seed]).TotalMinutes -lt 20){$allFlat=$false}}}
 if($allFlat -and $allHave -and ($now-$started).TotalMinutes -ge 20){
  "STOP all_seeds_flat_for_20m at=$($now.ToString('o'))" | Add-Content -Encoding UTF8 $out
  foreach($id in $ids){Stop-Process -Id $id -Force -ErrorAction SilentlyContinue}
  break
 }
 $alive=@(Get-Process -Id $ids -ErrorAction SilentlyContinue)
 if($alive.Count -eq 0){"COMPLETE all_workers_exited at=$($now.ToString('o'))" | Add-Content -Encoding UTF8 $out; break}
 Start-Sleep -Seconds 60
}
if((Get-Date) -ge $deadline){"MONITOR_END 150m at=$((Get-Date).ToString('o'))" | Add-Content -Encoding UTF8 $out}

