# 抓取 quack-fg 控制台窗口截图（PrintWindow，窗口被遮挡或会话锁屏时也能拿到画面）。
# 可选 -Clicks 在截图前按窗口客户区坐标（物理像素）依次点击：直接向窗口投递 WM_MOUSEMOVE /
# WM_LBUTTONDOWN / WM_LBUTTONUP，不依赖前台焦点，用于自动切换页面 / 触发按钮。
# 用法：pwsh -File scripts\shot.ps1 -Out shots\01-console.png [-Title "quack-fg 控制台"] [-Clicks "120,152;640,610"]
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Title = 'quack-fg 控制台',
    [string]$Proc = 'quack-fg',
    [string]$Clicks = '',
    [int]$DelayMs = 550,
    [int]$WaitMs = 0
)
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Text;
using System.Runtime.InteropServices;
public static class QfWin {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }
    public delegate bool EnumProc(IntPtr hWnd, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT r);
    [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr hWnd, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hWnd, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hWnd, uint msg, IntPtr w, IntPtr l);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hWnd);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder sb, int max);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr lParam);
    [DllImport("user32.dll")] public static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    public static IntPtr FindByTitle(string title) {
        IntPtr found = IntPtr.Zero;
        EnumWindows((h, l) => {
            if (!IsWindowVisible(h)) return true;
            var sb = new StringBuilder(512);
            GetWindowText(h, sb, 512);
            if (sb.ToString() == title) { found = h; return true; }
            return true;
        }, IntPtr.Zero);
        return found;
    }
}
"@
# 与系统 DPI 缩放解耦，保证窗口矩形 / 客户区坐标与屏幕坐标同为物理像素
[QfWin]::SetProcessDpiAwarenessContext([IntPtr]-4) | Out-Null
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$hwnd = [IntPtr]::Zero
do {
    $hwnd = [QfWin]::FindByTitle($Title)
    if ($hwnd -ne [IntPtr]::Zero) { break }
    Start-Sleep -Milliseconds 150
} while ($sw.ElapsedMilliseconds -lt $WaitMs)
if ($hwnd -eq [IntPtr]::Zero) {
    $p = Get-Process -Name $Proc -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowHandle -ne 0 } | Select-Object -First 1
    if ($p) { $hwnd = $p.MainWindowHandle }
}

# 依次点击（客户区坐标，物理像素）
if ($hwnd -ne [IntPtr]::Zero -and $Clicks.Trim().Length -gt 0) {
    Start-Sleep -Milliseconds 350
    foreach ($pair in $Clicks.Split(';')) {
        $xy = $pair.Trim().Split(',')
        if ($xy.Length -ne 2) { continue }
        $x = [int]$xy[0]; $y = [int]$xy[1]
        $lp = [IntPtr](($y -shl 16) -bor ($x -band 0xFFFF))
        [QfWin]::PostMessage($hwnd, 0x0200, [IntPtr]0, $lp) | Out-Null   # WM_MOUSEMOVE
        Start-Sleep -Milliseconds 110
        [QfWin]::PostMessage($hwnd, 0x0201, [IntPtr]1, $lp) | Out-Null   # WM_LBUTTONDOWN
        Start-Sleep -Milliseconds 90
        [QfWin]::PostMessage($hwnd, 0x0202, [IntPtr]0, $lp) | Out-Null   # WM_LBUTTONUP
        Start-Sleep -Milliseconds 560
    }
}
Start-Sleep -Milliseconds $DelayMs

$full = [System.IO.Path]::GetFullPath($Out)
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($full)) | Out-Null
$rect = New-Object QfWin+RECT
if ($hwnd -ne [IntPtr]::Zero) {
    [QfWin]::GetWindowRect($hwnd, [ref]$rect) | Out-Null
    $w = [Math]::Max(1, $rect.Right - $rect.Left)
    $h = [Math]::Max(1, $rect.Bottom - $rect.Top)
    $bmp = New-Object System.Drawing.Bitmap $w, $h
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $hdc = $g.GetHdc()
    $ok = [QfWin]::PrintWindow($hwnd, $hdc, 2)
    $g.ReleaseHdc($hdc)
    $g.Dispose()
    if ($ok) {
        $bmp.Save($full, [System.Drawing.Imaging.ImageFormat]::Png)
        $bmp.Dispose()
        Write-Output "saved $full (${w}x${h}) hwnd=$hwnd method=PrintWindow"
        return
    }
    $bmp.Dispose()
}
# 退路：整屏截图
$bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$w = $bounds.Width; $h = $bounds.Height
$bmp = New-Object System.Drawing.Bitmap $w, $h
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($bounds.Left, $bounds.Top, 0, 0, (New-Object System.Drawing.Size $w, $h))
$g.Dispose()
$bmp.Save($full, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
Write-Output "saved $full (${w}x${h}) method=Screen"