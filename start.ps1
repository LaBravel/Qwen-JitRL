# Qwen4-8G-JitRL launcher (open source, no packager/config file).
# Edit the parameters below when you need another port/model. The same file is
# also the source of the floating text overlay: start.ps1 -Overlay runs it.
param(
    [switch]$Overlay,

    # --- deployment root: app\ is the repository; runtime, model and state
    #     data live one level up, next to app\ ---
    [string]$StackRoot = (Split-Path -Parent $PSScriptRoot),

    # --- model / Strata backend ---
    [string]$ModelPath = (Join-Path $StackRoot 'strata-data\Models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'),
    [string]$CustomLabel = 'Qwen4-35B-A3B UD-IQ4_XS',
    [string]$DataDir = (Join-Path $StackRoot 'strata-data'),
    [string]$StrataCli = (Join-Path $StackRoot 'runtime\strata\control\bin\strata.cmd'),
    [string]$QwenModel = 'qwen4-35b-a3b-custom-qwen4-35b-a3b-ud-iq4-xs',
    [int]$QwenPort = 8080,
    [string]$KeyFile = (Join-Path $StackRoot 'api-key.txt'),

    # --- JitRL API ---
    [int]$JitRlPort = 8090,
    [string]$JitRlModel = 'qwen4-jitrl',
    [string]$NodeExe = (Join-Path $StackRoot 'runtime\node\node.exe'),
    [string]$StateDir = (Join-Path $StackRoot 'strata-data\jitrl'),

    # --- desktop text overlay ---
    [double]$OverlayRefreshHz = 2,
    [switch]$NoOverlay
)

$ErrorActionPreference = 'Stop'
$RepoRoot = $PSScriptRoot
$JitRlSource = Join-Path $RepoRoot 'src\server.mjs'

# Self-contained paths: the deployment folder carries app\ (this repository)
# next to runtime\, strata-data\, localappdata\, logs\ and api-key.txt.
$env:LOCALAPPDATA = Join-Path $StackRoot 'localappdata'
$env:STRATA_COMPONENTS_DIR = Join-Path $StackRoot 'runtime\strata\components'
$env:STRATA_DATA_DIR = Join-Path $StackRoot 'strata-data'

$overlaySource = @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Management;
using System.Runtime.InteropServices;
using System.Threading;
using System.Windows.Forms;

public static class Qwen4OverlayHost
{
    [StructLayout(LayoutKind.Sequential)]
    private struct FILETIME { public uint Low; public uint High; }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetSystemTimes(out FILETIME idle, out FILETIME kernel, out FILETIME user);

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MEMORYSTATUSEX
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

    private static readonly object Sync = new object();
    private static HashSet<int> _pids = new HashSet<int>();
    private static DateTime _pidsAt = DateTime.MinValue;
    private static DateTime _lastCpuAt = DateTime.MinValue;
    private static double _lastCpuSeconds;

    private static bool TryPid(string instance, out int pid)
    {
        pid = 0;
        string[] parts = instance.Split('_');
        return parts.Length > 1 && parts[0] == "pid" && int.TryParse(parts[1], out pid);
    }

    private static void RefreshPids()
    {
        if ((DateTime.UtcNow - _pidsAt).TotalMilliseconds < 1500) return;
        HashSet<int> pids = new HashSet<int>();
        try
        {
            using (ManagementObjectSearcher searcher = new ManagementObjectSearcher(
                "SELECT ProcessId, Name, CommandLine FROM Win32_Process"))
            {
                foreach (ManagementObject mo in searcher.Get())
                {
                    int pid = 0;
                    try { pid = Convert.ToInt32(mo["ProcessId"]); } catch { continue; }
                    string name = Convert.ToString(mo["Name"]) ?? "";
                    string cmd = Convert.ToString(mo["CommandLine"]) ?? "";
                    bool ours = false;
                    if (name.Equals("strata.exe", StringComparison.OrdinalIgnoreCase))
                        ours = cmd.IndexOf("--serve", StringComparison.OrdinalIgnoreCase) >= 0 &&
                               cmd.IndexOf("qwen4-35b-a3b-ud-iq4", StringComparison.OrdinalIgnoreCase) >= 0;
                    else if (name.Equals("strata-vision.exe", StringComparison.OrdinalIgnoreCase))
                        ours = true;
                    else if (name.Equals("python.exe", StringComparison.OrdinalIgnoreCase))
                        ours = (cmd.IndexOf("serve.server", StringComparison.OrdinalIgnoreCase) >= 0 ||
                                cmd.IndexOf("strata_control.runtime", StringComparison.OrdinalIgnoreCase) >= 0) &&
                               cmd.IndexOf("qwen4-35b-a3b-ud-iq4", StringComparison.OrdinalIgnoreCase) >= 0;
                    if (ours) pids.Add(pid);
                }
            }
        }
        catch { }

        try
        {
            string stateDir = Environment.GetEnvironmentVariable("QWEN4_STATE_DIR");
            if (string.IsNullOrEmpty(stateDir)) stateDir = @"D:\Qwen4-8G-JitRL\strata-data\jitrl";
            string pidFile = Path.Combine(stateDir, "api.pid");
            if (File.Exists(pidFile))
            {
                int apiPid;
                if (int.TryParse(File.ReadAllText(pidFile).Trim(), out apiPid) && apiPid > 0)
                    pids.Add(apiPid);
            }
        }
        catch { }

        _pids = pids;
        _pidsAt = DateTime.UtcNow;
    }

    private static void StackSnapshot(out double cpuPct, out double gpuPct, out double ramGb, out double vramGb)
    {
        lock (Sync)
        {
            RefreshPids();
            double cpuSeconds = 0;
            double ramBytes = 0;
            foreach (int pid in _pids)
            {
                try
                {
                    using (Process p = Process.GetProcessById(pid))
                    {
                        cpuSeconds += p.TotalProcessorTime.TotalSeconds;
                        ramBytes += p.WorkingSet64;
                    }
                }
                catch { }
            }
            DateTime now = DateTime.UtcNow;
            cpuPct = 0;
            if (_lastCpuAt != DateTime.MinValue)
            {
                double dt = (now - _lastCpuAt).TotalSeconds;
                if (dt > 0)
                    cpuPct = Math.Max(0, (_lastCpuSeconds > 0 ? (cpuSeconds - _lastCpuSeconds) : 0) / dt / Environment.ProcessorCount * 100.0);
            }
            _lastCpuAt = now;
            _lastCpuSeconds = cpuSeconds;
            ramGb = ramBytes / 1073741824.0;

            double gpu = 0, vram = 0;
            try
            {
                PerformanceCounterCategory engine = new PerformanceCounterCategory("GPU Engine");
                foreach (string inst in engine.GetInstanceNames())
                {
                    int pid;
                    if (!TryPid(inst, out pid) || !_pids.Contains(pid)) continue;
                    try
                    {
                        using (PerformanceCounter pc = new PerformanceCounter("GPU Engine", "Utilization Percentage", inst, true))
                            gpu += pc.NextValue();
                    }
                    catch { }
                }
            }
            catch { }
            try
            {
                PerformanceCounterCategory mem = new PerformanceCounterCategory("GPU Process Memory");
                foreach (string inst in mem.GetInstanceNames())
                {
                    int pid;
                    if (!TryPid(inst, out pid) || !_pids.Contains(pid)) continue;
                    try
                    {
                        using (PerformanceCounter pc = new PerformanceCounter("GPU Process Memory", "Dedicated Usage", inst, true))
                            vram += pc.NextValue();
                    }
                    catch { }
                }
            }
            catch { }
            gpuPct = Math.Max(0, Math.Min(999, gpu));
            vramGb = vram / 1073741824.0;
        }
    }

    public sealed class OverlayForm : Form
    {
        private readonly Label _title, _cpu, _gpu, _ram, _vram, _close, _grip;
        private readonly System.Threading.Timer _timer;
        private bool _dragging;
        private bool _resizing;
        private Point _dragStart;
        private Point _resizeStart;
        private Size _resizeSize;
        private int _busy;
        private static readonly Color KeyColor = Color.FromArgb(255, 0, 255);

        public OverlayForm(double refreshHz)
        {
            FormBorderStyle = FormBorderStyle.None;
            ShowInTaskbar = false;
            TopMost = true;
            StartPosition = FormStartPosition.Manual;
            AllowTransparency = true;
            BackColor = KeyColor;
            TransparencyKey = KeyColor;
            Opacity = 1.0;
            MinimumSize = new Size(210, 125);
            Size size = new Size(330, 154);
            Size = size;
            Location = new Point(Screen.PrimaryScreen.WorkingArea.Right - size.Width - 20,
                                 Screen.PrimaryScreen.WorkingArea.Top + 40);
            ForeColor = Color.FromArgb(0, 255, 90);
            Font = new Font("Consolas", 10.5f, FontStyle.Regular);

            _title = NewLabel("Qwen4-8G-JitRL", 0, 0, true);
            _close = NewLabel("\u00D7", size.Width - 26, 0, false);
            _cpu = NewLabel("CPU   --", 0, 28, false);
            _gpu = NewLabel("GPU   --", 0, 50, false);
            _ram = NewLabel("RAM   --", 0, 72, false);
            _vram = NewLabel("VRAM  --", 0, 94, false);
            _grip = NewLabel("\u25E2", size.Width - 20, size.Height - 22, false);
            _grip.Anchor = AnchorStyles.Bottom | AnchorStyles.Right;
            _grip.Cursor = Cursors.SizeNWSE;
            _close.Anchor = AnchorStyles.Top | AnchorStyles.Right;
            Controls.AddRange(new Control[] { _title, _close, _cpu, _gpu, _ram, _vram, _grip });

            _close.Click += (s, e) => Application.Exit();
            _close.Cursor = Cursors.Hand;
            _grip.MouseDown += (s, e) =>
            {
                if (e.Button == MouseButtons.Left)
                {
                    _resizing = true;
                    _resizeStart = Cursor.Position;
                    _resizeSize = Size;
                    _grip.Capture = true;
                }
            };
            _grip.MouseMove += (s, e) =>
            {
                if (!_resizing) return;
                Point now = Cursor.Position;
                int w = Math.Max(MinimumSize.Width, _resizeSize.Width + (now.X - _resizeStart.X));
                int h = Math.Max(MinimumSize.Height, _resizeSize.Height + (now.Y - _resizeStart.Y));
                Size = new Size(w, h);
            };
            _grip.MouseUp += (s, e) => { _resizing = false; _grip.Capture = false; };
            HookDrag(this); HookDrag(_title); HookDrag(_cpu); HookDrag(_gpu); HookDrag(_ram); HookDrag(_vram);

            double hz = Math.Max(0.05, refreshHz);
            int interval = Math.Max(100, (int)(1000.0 / hz));
            _timer = new System.Threading.Timer(_ => RefreshMetrics(), null, 0, interval);
            FormClosed += (s, e) => _timer.Dispose();
        }

        private Label NewLabel(string text, int x, int y, bool bold)
        {
            Label label = new Label();
            label.Text = text;
            label.AutoSize = true;
            label.Location = new Point(x, y);
            label.BackColor = KeyColor;
            label.ForeColor = ForeColor;
            label.Font = new Font("Consolas", bold ? 10.5f : 10.0f, bold ? FontStyle.Bold : FontStyle.Regular);
            return label;
        }

        protected override void WndProc(ref Message m)
        {
            base.WndProc(ref m);
            const int WM_NCHITTEST = 0x84;
            if (m.Msg == WM_NCHITTEST && m.Result.ToInt32() == 1)
            {
                Point p = PointToClient(Cursor.Position);
                const int b = 7;
                bool left = p.X <= b, right = p.X >= ClientSize.Width - b;
                bool top = p.Y <= b, bottom = p.Y >= ClientSize.Height - b;
                int hit = 0;
                if (left && top) hit = 13;
                else if (right && top) hit = 14;
                else if (left && bottom) hit = 16;
                else if (right && bottom) hit = 17;
                else if (left) hit = 10;
                else if (right) hit = 11;
                else if (top) hit = 12;
                else if (bottom) hit = 15;
                if (hit != 0) m.Result = (IntPtr)hit;
            }
        }

        private void HookDrag(Control control)
        {
            control.MouseDown += (s, e) => { if (e.Button == MouseButtons.Left) { _dragging = true; _dragStart = e.Location; } };
            control.MouseMove += (s, e) =>
            {
                if (_dragging)
                {
                    Point screen = control.PointToScreen(e.Location);
                    Location = new Point(screen.X - _dragStart.X, screen.Y - _dragStart.Y);
                }
            };
            control.MouseUp += (s, e) => { _dragging = false; };
        }

        private void RefreshMetrics()
        {
            if (Interlocked.Exchange(ref _busy, 1) == 1) return;
            try
            {
                double cpu, gpu, ramUsed, vramUsed;
                StackSnapshot(out cpu, out gpu, out ramUsed, out vramUsed);
                if (IsDisposed) return;
                BeginInvoke((Action)(() =>
                {
                    _cpu.Text = string.Format(CultureInfo.InvariantCulture, "CPU   {0,5:0.0}%", cpu);
                    _gpu.Text = string.Format(CultureInfo.InvariantCulture, "GPU   {0,5:0.0}%", gpu);
                    _ram.Text = string.Format(CultureInfo.InvariantCulture, "RAM   {0,5:0.0} GB", ramUsed);
                    _vram.Text = string.Format(CultureInfo.InvariantCulture, "VRAM  {0,5:0.0} GB", vramUsed);
                }));
            }
            catch { }
            finally { Interlocked.Exchange(ref _busy, 0); }
        }
    }

    public static void Run(double refreshHz)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new OverlayForm(refreshHz));
    }
}
'@

function Test-Port([int]$Port) {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $ar = $client.BeginConnect('127.0.0.1', $Port, $null, $null)
        if (-not $ar.AsyncWaitHandle.WaitOne(300)) { $client.Close(); return $false }
        $client.EndConnect($ar)
        $client.Close()
        return $true
    } catch { return $false }
}

if ($Overlay) {
    $env:QWEN4_STATE_DIR = $StateDir
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    Add-Type -TypeDefinition $overlaySource -ReferencedAssemblies 'System.Windows.Forms','System.Drawing','System.Management','System.Core'
    [Qwen4OverlayHost]::Run([double]$OverlayRefreshHz)
    exit 0
}

New-Item -ItemType Directory -Force -Path $StateDir, (Join-Path $StateDir 'policy-logs') | Out-Null
$key = if (Test-Path -LiteralPath $KeyFile) { (Get-Content -LiteralPath $KeyFile -Raw).Trim() } else { '' }

# Qwen4 / Strata, with the same tuning as the known-good 8GB + SSD profile.
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:STRATA_RESIDENT_HEADROOM_GIB = '0.8'
$env:STRATA_ARENA_PIN_GIB = '0'
$env:STRATA_RAM_KEEP_GIB = '8'
$env:STRATA_ROUTE_TAIL_SKIP = '0'
$env:STRATA_KV_GROW_FLOOR = '16'
$env:STRATA_PREFILL_WARM = '0'
$env:STRATA_DF2_BF16_RING = '1'
$env:STRATA_DF2_SHADOW_SKIP = '1'
$env:STRATA_EXPDEC = '1'
$env:STRATA_GDN_NORM_WARP = '1'
$env:STRATA_GRAPH_PRIO = '1'
$env:STRATA_GR_FUSED = '1'
$env:STRATA_HC_Q8_FAST = '1'
$env:STRATA_HEAD_WIDE2 = '1'
$env:STRATA_Q6K_CPASYNC = '1'
$env:STRATA_SELECT_TC_V2 = '1'
$env:STRATA_SOLO_DF2_DEFER = '1'
$env:STRATA_SPEC_GUMBEL = '1'

if (-not (Test-Path -LiteralPath $StrataCli)) { throw "Strata CLI not found: $StrataCli" }
if (-not (Test-Path -LiteralPath $ModelPath)) { throw "Model not found: $ModelPath" }
if (-not (Test-Port $QwenPort)) {
    Write-Host "Starting Strata model: $ModelPath (port $QwenPort)"
    $launchArgs = @(
        'launch',
        '--model-path', $ModelPath,
        '--custom-label', $CustomLabel,
        '--data-dir', $DataDir,
        '--context', '1m',
        '--kv', 'q4_0',
        '--vision', 'cpu',
        '--mtp', 'off',
        '--drafting', 'dflash2',
        '--port', [string]$QwenPort,
        '--api-key', $key,
        '--access', 'local',
        '--tune', 'skip',
        '--set', 'adapt-async=1',
        '--set', 'conversation-cache-mib=512',
        '--set', 'draft-cap=6',
        '--set', 'draft-conf=0.80',
        '--set', 'expert-cache=3000',
        '--set', 'host-core=last',
        '--set', 'kv-resident=20480',
        '--set', 'pcie-frac=0.25',
        '--set', 'pool-affinity=p-cores',
        '--set', 'prefill=4096',
        '--set', 'prompt-cache=6',
        '--set', 'resident-budget-gib=6',
        '--set', 'spec=6',
        '--set', 'vram-reserve-mib=640',
        '--yes', '--no-tui'
    )
    & $StrataCli @launchArgs
    if ($LASTEXITCODE -ne 0) { throw "Strata launch failed: $LASTEXITCODE" }
} else {
    Write-Host "Qwen4 already listening on $QwenPort"
}

# JitRL API, from this repository's source. No packaged exe/node runtime.
$env:STRATA_QWEN4_API_KEY = $key
$env:QWEN4_BASE_URL = "http://127.0.0.1:$QwenPort/v1"
$env:QWEN4_MODEL = $QwenModel
$env:JITRL_MODEL = $JitRlModel
$env:JITRL_PORT = [string]$JitRlPort
$env:JITRL_HOST = '127.0.0.1'
$env:JITRL_MODE = 'policy'
$env:JITRL_AUTO_EVALUATE = 'llm'
$env:JITRL_POLICY_CANDIDATES = '3'
$env:JITRL_POLICY_ANALYSIS = '0'
$env:JITRL_MEMORY_PATH = Join-Path $StateDir 'memory.json'
$env:JITRL_TRAJECTORY_PATH = Join-Path $StateDir 'trajectories.json'
$env:JITRL_POLICY_LOG_DIR = Join-Path $StateDir 'policy-logs'
$env:JITRL_DEBUG = '1'

$pidFile = Join-Path $StateDir 'api.pid'
if (-not (Test-Port $JitRlPort)) {
    if (-not (Test-Path -LiteralPath $JitRlSource)) { throw "JitRL source not found: $JitRlSource" }
    $node = if (Test-Path -LiteralPath $NodeExe) { $NodeExe } else { (Get-Command node.exe -ErrorAction Stop).Source }
    $serverDir = Split-Path $JitRlSource -Parent
    $out = Join-Path $StateDir 'api.out.log'
    $err = Join-Path $StateDir 'api.err.log'
    $p = Start-Process -FilePath $node -ArgumentList 'server.mjs' -WorkingDirectory $serverDir -WindowStyle Hidden `
        -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
    $p.Id | Set-Content -LiteralPath $pidFile
    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-Port $JitRlPort) { $ready = $true; break }
    }
    if (-not $ready) { throw "JitRL API did not start on $JitRlPort; see $err" }
    Write-Host "JitRL API started: pid=$($p.Id) port=$JitRlPort"
} else {
    Write-Host "JitRL API already listening on $JitRlPort"
}

$harnessBase = "http://127.0.0.1:$JitRlPort/v1"
Write-Host ""
Write-Host "Harness connection"
Write-Host "  baseURL : $harnessBase"
Write-Host "  model   : $JitRlModel"
Write-Host "  apiKey  : $(if ($key) { 'from ' + $KeyFile } else { 'not set' })"
Write-Host "  context : 1048576"
Write-Host "  input   : text, image"
Write-Host ""

if (-not $NoOverlay) {
    $overlayPidFile = Join-Path $StateDir 'overlay.pid'
    $already = $false
    if (Test-Path -LiteralPath $overlayPidFile) {
        $old = [int](Get-Content -LiteralPath $overlayPidFile -Raw)
        if (Get-Process -Id $old -ErrorAction SilentlyContinue) { $already = $true }
    }
    if (-not $already) {
        $env:QWEN4_STATE_DIR = $StateDir
        $logDir = Join-Path $StackRoot 'logs'
        New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        $overlayArgs = @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"' + $PSCommandPath + '"'),'-Overlay','-OverlayRefreshHz', $OverlayRefreshHz.ToString([Globalization.CultureInfo]::InvariantCulture))
        $op = Start-Process -FilePath 'powershell.exe' -ArgumentList $overlayArgs -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $logDir 'overlay.out.log') `
            -RedirectStandardError (Join-Path $logDir 'overlay.err.log') -PassThru
        $op.Id | Set-Content -LiteralPath $overlayPidFile
        Write-Host "Overlay started: pid=$($op.Id), refresh=${OverlayRefreshHz}Hz"
    }
}
