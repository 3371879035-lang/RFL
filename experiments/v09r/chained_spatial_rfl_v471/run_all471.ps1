$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$py='D:\强化反馈学习\.venv-v09\Scripts\python.exe'
$env:PYTHONIOENCODING='utf-8'
foreach ($a in @('timed','calibrate','blind')) {
 if ($a -eq 'timed') { & $py -B run471.py timed 0 pilot } else { & $py -B run471.py $a }
 if ($LASTEXITCODE -ne 0) { throw "stage $a failed: $LASTEXITCODE" }
}
& $py -B audit471.py --write
if ($LASTEXITCODE -ne 0) {throw 'audit failed'}
& $py -B report471.py
if ($LASTEXITCODE -ne 0) {throw 'report failed'}
& $py -B audit471.py

