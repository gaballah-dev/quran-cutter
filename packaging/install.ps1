# Installs for the current user only. Needs no administrator rights.
param([string]$Dest, [switch]$Quiet)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
$name = 'قص التلاوة'

function Show-Note($text, $icon = 'Information') {
    if ($Quiet) { Write-Output $text; return }
    $rtl = [Windows.Forms.MessageBoxOptions]::RtlReading -bor [Windows.Forms.MessageBoxOptions]::RightAlign
    [void][Windows.Forms.MessageBox]::Show($text, $name, 'OK', $icon, 'Button1', $rtl)
}

try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'الأداة محتاجة ويندوز 64 بت.' }
    if (-not $Dest) {
        # The speech engine cannot open its model from a path with Arabic letters.
        $base = $env:LOCALAPPDATA
        if ($base -match '[^\x00-\x7F]') { $base = $env:ProgramData }
        $Dest = Join-Path $base 'QuranCutter'
    }
    $running = Get-Process python, pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Dest\*" }
    if ($running) { throw 'الأداة مفتوحة دلوقتي. دوس "اقفل الأداة" جواها، وبعدها شغّل التثبيت تاني.' }

    Write-Host 'Installing, please wait...'
    foreach ($part in 'python', 'app') {
        # The app folder also holds the user's own results, so nothing in it is deleted.
        $mode = if ($part -eq 'python') { '/MIR' } else { '/E' }
        robocopy "$PSScriptRoot\$part" "$Dest\$part" $mode /R:2 /W:1 /NFL /NDL /NJH /NJS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { throw 'النسخ ما كملش. اتأكد إن فيه مساحة فاضية حوالي 600 ميجا.' }
    }

    if (-not $Quiet) {
        # Saved under a Latin name first: the shortcut tool fails on Arabic names on some systems.
        $desktop = [Environment]::GetFolderPath('Desktop')
        $temp = Join-Path $Dest 'QuranCutter.lnk'
        $s = (New-Object -ComObject WScript.Shell).CreateShortcut($temp)
        $s.TargetPath = "$Dest\python\pythonw.exe"
        $s.Arguments = "`"$Dest\app\app.py`""
        $s.WorkingDirectory = "$Dest\app"
        $s.IconLocation = "$Dest\app\icon.ico"
        $s.Save()
        Move-Item -LiteralPath $temp -Destination (Join-Path $desktop "$name.lnk") -Force
    }
    Show-Note "التثبيت خلص. افتح `"$name`" من سطح المكتب. أول مرة ممكن تاخد دقيقة."
    exit 0
}
catch {
    Show-Note "التثبيت ما كملش.`n$($_.Exception.Message)" 'Error'
    exit 1
}
