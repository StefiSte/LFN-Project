param(
    [switch]$Force,
    [int]$Factor = 100
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Invoke-Python {
    param([string[]]$Arguments)
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python exited with code $LASTEXITCODE"
    }
}

function Invoke-Step {
    param(
        [string]$Name,
        [scriptblock]$Action
    )
    Write-Host "== $Name =="
    try {
        & $Action
    }
    catch {
        Write-Host "FAILED: $Name" -ForegroundColor Red
        throw
    }
}

function Test-ProcessedMetadata {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return $false
    }
    & python -c "import numpy as np,sys; d=np.load(sys.argv[1]); sys.exit(0 if {'raw_lines','self_loops_removed','duplicates_merged'} <= set(d.files) else 1)" $Path *> $null
    return ($LASTEXITCODE -eq 0)
}

$nets = @(
    @{ Name = "CollegeMsg"; Url = "https://snap.stanford.edu/data/CollegeMsg.txt.gz" },
    @{ Name = "email-Eu-core"; Url = "https://snap.stanford.edu/data/email-Eu-core.txt.gz" },
    @{ Name = "wiki-Vote"; Url = "https://snap.stanford.edu/data/wiki-Vote.txt.gz" }
)

Invoke-Step "M1: preprocess CollegeMsg, email-Eu-core, wiki-Vote" {
    New-Item -ItemType Directory -Force -Path "data" | Out-Null
    foreach ($network in $nets) {
        $raw = Join-Path "data" ($network.Name + ".gz")
        $processed = Join-Path "data\processed" ($network.Name + ".npz")
        if (-not $Force -and (Test-ProcessedMetadata $processed)) {
            Write-Host "M1: $($network.Name) already preprocessed"
            continue
        }
        if (-not (Test-Path -LiteralPath $raw)) {
            Write-Host "Downloading $($network.Name) from SNAP"
            Invoke-WebRequest -Uri $network.Url -OutFile $raw
        }
        Invoke-Python @("-m", "src.preprocessing", $network.Name)
    }
}

Invoke-Step "M2: convergence for models A and B" {
    $complete = ((Test-Path "results\CollegeMsg\A\convergence.csv") -and
                 (Test-Path "results\CollegeMsg\B\convergence.csv"))
    if (-not $Force -and $complete) {
        Write-Host "M2 outputs already exist"
        return
    }
    foreach ($model in @("A", "B")) {
        Invoke-Python @(
            "-m", "src.convergence", "CollegeMsg", "--model", $model,
            "--chains", "5", "--checkpoints",
            "0.1,0.2,0.5,1,2,5,10,20,50,100,200,500,1000", "--seed", "0"
        )
    }
}

Invoke-Step "M3: z-score stability for models A and B" {
    $complete = ((Test-Path "results\CollegeMsg\A\zscore_stability.csv") -and
                 (Test-Path "results\CollegeMsg\B\zscore_stability.csv"))
    if (-not $Force -and $complete) {
        Write-Host "M3 outputs already exist"
        return
    }
    foreach ($model in @("A", "B")) {
        Invoke-Python @(
            "-m", "src.zscore_stability", "CollegeMsg", "--model", $model,
            "--P", "100", "--factors", "10,100,1000", "--seed", "0"
        )
    }
}

Invoke-Step "M4: 100 null graphs per model" {
    $complete = $true
    foreach ($model in @("A", "B")) {
        $summary = Join-Path "results\CollegeMsg\$model" "run_summary.json"
        if (-not (Test-Path -LiteralPath $summary)) {
            $complete = $false
            continue
        }
        $settings = Get-Content -Raw -LiteralPath $summary | ConvertFrom-Json
        if ($settings.P -ne 100 -or [double]$settings.factor -ne $Factor -or
            $settings.seed -ne 0 -or $settings.model -ne $model) {
            $complete = $false
        }
    }
    if (-not $Force -and $complete) {
        Write-Host "M4 outputs already match P=100, factor=$Factor, seed=0"
        return
    }
    Invoke-Python @(
        "-m", "src.pipeline", "CollegeMsg", "--models", "A,B",
        "--P", "100", "--factor", "$Factor", "--seed", "0"
    )
}

Invoke-Step "M5: ESU and RAND-ESU, 10 seeds" {
    $cuts = @("0,0,0.5", "0,0,0.8")
    $complete = $true
    foreach ($seed in 0..9) {
        if (-not (Test-Path "results\CollegeMsg\counting\esu_s$seed.json")) {
            $complete = $false
        }
        foreach ($cut in $cuts) {
            $label = $cut.Replace(",", "-")
            $path = "results\CollegeMsg\counting\randesu_cp${label}_s${seed}.json"
            if (-not (Test-Path $path)) {
                $complete = $false
            }
        }
    }
    if (-not $Force -and $complete) {
        Write-Host "M5 outputs for all 10 seeds already exist"
        return
    }
    foreach ($seed in 0..9) {
        Invoke-Python @(
            "-m", "src.motif_counting", "CollegeMsg", "--method", "esu",
            "--seed", "$seed"
        )
        foreach ($cut in $cuts) {
            Invoke-Python @(
                "-m", "src.motif_counting", "CollegeMsg", "--method", "randesu",
                "--cut-prob", $cut, "--seed", "$seed"
            )
        }
    }
}

Invoke-Step "Midterm report" {
    $outputs = @(
        "results\summary\network_stats.csv",
        "results\summary\zscores_all.csv",
        "results\summary\zstability_summary.csv",
        "results\summary\counting_all.csv",
        "results\summary\run_info.json",
        "results\summary\figures\fig_mid_convergence.pdf",
        "results\summary\figures\fig_mid_zscores.pdf",
        "results\summary\tables\tab_mid_networks.tex",
        "results\summary\tables\tab_mid_counting.tex",
        "results\summary\tables\tab_mid_zscores.tex"
    )
    $complete = $true
    foreach ($output in $outputs) {
        if (-not (Test-Path $output)) {
            $complete = $false
            break
        }
    }
    if (-not $Force -and $complete) {
        Write-Host "Report outputs already exist"
        return
    }
    Invoke-Python @(
        "-m", "src.report", "--midterm",
        "--nets", "CollegeMsg,email-Eu-core,wiki-Vote", "--k", "$Factor"
    )
}

Write-Host "Midterm experiments and report completed."
