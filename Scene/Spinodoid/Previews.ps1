# Export the self-contained report with a local Edge build in headless mode.
param([string]$Browser = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe")
$ErrorActionPreference = "Stop"
$folder = (Resolve-Path -LiteralPath "$PSScriptRoot/../../build/Spinodoid").Path
$report = Join-Path $folder "report.html"
$uri = [System.Uri]::new($report).AbsoluteUri
$base = @("--headless=new", "--disable-gpu", "--force-device-scale-factor=1",
    "--disable-background-networking", "--disable-extensions", "--disable-sync",
    "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
    "--user-data-dir=`"$folder/browser-test`"", "--virtual-time-budget=8000")

function Export-SpinodoidFigure {
    param([string]$Name, [string]$Size)
    $file = Join-Path $folder "$Name.png"
    $url = if ($Name -eq "page") { $uri } else { "$uri`?figure=$Name" }
    $options = $base + @("--window-size=$Size", "--screenshot=`"$file`"", $url)
    $proc = Start-Process -FilePath $Browser -ArgumentList $options -WindowStyle Hidden -PassThru
    if (-not $proc.WaitForExit(45000)) { throw "Browser did not finish $Name" }
    Get-Item -LiteralPath $file | Select-Object Name,Length
}

Export-SpinodoidFigure "comparison" "1460,1120"
Export-SpinodoidFigure "spatial" "1460,1020"
Export-SpinodoidFigure "reflection" "1460,1040"
Export-SpinodoidFigure "page" "1440,1410"

$script = Get-Content -LiteralPath "$PSScriptRoot/TestReport.js" -Encoding UTF8 -Raw
$source = Get-Content -LiteralPath $report -Encoding UTF8 -Raw
$test = Join-Path $folder "test-report.html"
$source.Replace("</body>","<script>$script</script></body>") | Set-Content -LiteralPath $test -Encoding UTF8
foreach ($size in "1440,1200","430,860") {
    $status = Join-Path $folder "ui-$size.txt"
    $params = $base + @("--window-size=$size", "--dump-dom", [System.Uri]::new($test).AbsoluteUri)
    $proc = Start-Process -FilePath $Browser -ArgumentList $params -WindowStyle Hidden -PassThru -RedirectStandardOutput $status
    if (-not $proc.WaitForExit(45000)) { throw "Browser did not finish test" }
    if (-not (Select-String -LiteralPath $status -Pattern "PASS 132 states" -Quiet)) {
        throw "Offline report test failed for $size"
    }
    Write-Output "PASS 132 states $size"
}
