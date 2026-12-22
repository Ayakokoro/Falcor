# Optional offline figure export after MakeReport.py and TestReport.py.
param([string]$Browser = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe")
$ErrorActionPreference = "Stop"
$dest = (Resolve-Path -LiteralPath "$PSScriptRoot/../../../build/Poplar/LongRange").Path
function Export-PoplarPanel {
    param([string]$Name, [string]$Size, [string]$Section = "")
    $page = if ($Section) { "panels.html" } else { "report.html" }
    $uri = [System.Uri]::new((Resolve-Path -LiteralPath "$dest/$page").Path).AbsoluteUri
    if ($Section) { $uri += "?panel=$Section" }
    $file = Join-Path $dest "$Name.png"
    $options = @("--headless=new", "--disable-gpu", "--disable-background-networking",
        "--disable-extensions", "--disable-sync", "--no-first-run", "--no-default-browser-check",
        "--hide-scrollbars", "--force-device-scale-factor=1", "--window-size=$Size",
        "--virtual-time-budget=14000", "--user-data-dir=`"$dest/browser-test`"",
        "--screenshot=`"$file`"", $uri)
    $started = [DateTime]::UtcNow
    $process = Start-Process -FilePath $Browser -ArgumentList $options -WindowStyle Hidden -PassThru
    if (-not $process.WaitForExit(45000)) { throw "Timed out exporting $Name" }
    $output = Get-Item -LiteralPath $file
    if ($process.ExitCode -ne 0 -or $output.LastWriteTimeUtc -lt $started -or !$output.Length) {
        throw "Browser failed to export $Name"
    }
    $output | Select-Object Name,Length
}
Export-PoplarPanel report "1490,972"
Export-PoplarPanel rays "1450,920" ray
Export-PoplarPanel cases "1440,1150" cases
Export-PoplarPanel distance "1450,1490" "average,control"
Export-PoplarPanel correlation "1450,960" correlation
