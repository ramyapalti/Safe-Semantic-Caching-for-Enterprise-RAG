# Laptop side: build the archive to copy to the H200 server (no GitHub credentials needed there).
#   safecache.tgz           this folder as it is on disk (judge branch + jobs/ + any uncommitted edits)
#   safecache-pipeline.tgz  (old, only with -PipelineRef origin/pipeline) the pipeline branch, git archive
# Usage (PowerShell, from anywhere):
#   powershell -ExecutionPolicy Bypass -File jobs\pack.ps1
#   powershell -ExecutionPolicy Bypass -File jobs\pack.ps1 -OutDir $HOME\Desktop
param(
  # [string]$PipelineRef = "origin/pipeline",
  [string]$PipelineRef = "",
  [string]$OutDir = ""
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $OutDir) { $OutDir = Split-Path $repo -Parent }
$main = Join-Path $OutDir "safecache.tgz"
$pipe = Join-Path $OutDir "safecache-pipeline.tgz"

Push-Location $repo
try {
  git fetch origin --prune
  if ($LASTEXITCODE -ne 0) { Write-Warning "git fetch failed: packing the last fetched $PipelineRef" }

  # Windows tar (bsdtar). Leave out environments, model weights, caches and old local logs.
  tar -czf $main --exclude=.git --exclude=.claude --exclude=.venv --exclude=.venv-vllm --exclude=models `
      --exclude=.hf --exclude=.uv-cache --exclude=__pycache__ --exclude=.pytest_cache --exclude=logs `
      --exclude=*.tgz .
  if ($LASTEXITCODE -ne 0) { throw "tar failed" }

  if ($PipelineRef) {
    git archive --format=tar.gz -o $pipe $PipelineRef
    if ($LASTEXITCODE -ne 0) { throw "git archive $PipelineRef failed" }
    $pipeCommit = (git rev-parse --short $PipelineRef)
  }
  $judgeCommit = (git rev-parse --short HEAD)
} finally { Pop-Location }

"{0,-28} {1,8:N1} MB   (HEAD @ $judgeCommit + uncommitted edits)" -f "safecache.tgz", ((Get-Item $main).Length / 1MB)
if ($PipelineRef) {
  "{0,-28} {1,8:N1} MB   ($PipelineRef @ $pipeCommit)" -f "safecache-pipeline.tgz", ((Get-Item $pipe).Length / 1MB)
}
""
"Next (replace <user>@<server> with your H200 login):"
# "  scp `"$main`" `"$pipe`" <user>@<server>:~/"
if ($PipelineRef) { "  scp `"$main`" `"$pipe`" <user>@<server>:~/" } else { "  scp `"$main`" <user>@<server>:~/" }
