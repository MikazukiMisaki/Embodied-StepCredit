#!/usr/bin/env pwsh
# Local PDF downloader for Embodied-StepCredit references.
# Parses BibTeX entries individually (no cross-entry matching) + non-arXiv PDFs from paper/priority-audit.md.
# Usage: pwsh -File references/download_papers.ps1

$ErrorActionPreference = "Continue"
$repoRoot = Split-Path -Parent $PSScriptRoot
$outDir = Join-Path $PSScriptRoot "papers"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$bibPath = Join-Path $PSScriptRoot "references.bib"
$auditPath = Join-Path $repoRoot "paper\priority-audit.md"

$targets = @{}

$bibText = Get-Content $bibPath -Raw -Encoding UTF8
foreach ($entry in ($bibText -split '(?m)(?=^@\w+\{)')) {
  if ($entry -match '^@\w+\{([^,]+),' -and $entry -match 'eprint\s*=\s*\{([^}]+)\}') {
    $key = $entry -replace '(?s)^@\w+\{([^,]+),.*$', '$1'
    $id  = [regex]::Match($entry, 'eprint\s*=\s*\{([^}]+)\}').Groups[1].Value.Trim()
    $targets["$($key.Trim())_${id}.pdf"] = "https://arxiv.org/pdf/${id}.pdf"
  }
}

if (Test-Path $auditPath) {
  $auditText = Get-Content $auditPath -Raw -Encoding UTF8
  foreach ($m in [regex]::Matches($auditText, '\((https://[^\s\)]+\.pdf)\)')) {
    $u = $m.Groups[1].Value
    if ($u -notmatch 'arxiv\.org') {
      $fname = [System.IO.Path]::GetFileName(($u -split '\?')[0])
      if (-not $targets.ContainsKey($fname)) {
        $targets[$fname] = $u
      }
    }
  }
}

$ok = 0; $fail = 0
foreach ($kv in ($targets.GetEnumerator() | Sort-Object Name)) {
  $dest = Join-Path $outDir $kv.Key
  if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 10000)) {
    Write-Host "[SKIP] $($kv.Key)"
    $ok++; continue
  }
  Write-Host "[GET ] $($kv.Key) ..."
  curl.exe -sSL --fail --retry 2 --max-time 60 -A "Mozilla/5.0" -o $dest $kv.Value
  if ($LASTEXITCODE -eq 0 -and (Test-Path $dest) -and ((Get-Item $dest).Length -gt 10000)) {
    $sha = (Get-FileHash -Algorithm SHA256 $dest).Hash.ToLower()
    Write-Host "[ OK ] $($kv.Key) ($((Get-Item $dest).Length) bytes, sha256=$($sha.Substring(0,12))...)"
    $ok++
  } else {
    Write-Warning "[FAIL] $($kv.Key)"
    Remove-Item $dest -ErrorAction SilentlyContinue
    $fail++
  }
}
Write-Host "Completed: $ok succeeded, $fail failed. Saved in $outDir"
