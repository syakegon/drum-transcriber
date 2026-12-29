# Windows の準備。windows-setup.cmd をダブルクリックすると動く。
# 入っていないものだけを winget で入れ、Python の部品とAIのモデルを取得する。何度実行してもよい。
Set-Location -LiteralPath $PSScriptRoot

function Update-Path {
    # 入れたばかりのものを、画面を開き直さずに使えるようにする
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}
function Stop-Setup([string]$Message) {
    Write-Host ''
    Write-Host $Message -ForegroundColor Red
    exit 1
}
function Test-Command([string]$Name) {
    return [bool](Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue)
}

$tools = @(
    @{ Command = 'uv'; Id = 'astral-sh.uv' },
    @{ Command = 'git'; Id = 'Git.Git' },
    @{ Command = 'ffmpeg'; Id = 'Gyan.FFmpeg' }
)
Write-Host '1/3 必要なプログラムを確かめます'
foreach ($tool in $tools) {
    if (Test-Command $tool.Command) {
        Write-Host ('  ' + $tool.Command + '：入っています')
        continue
    }
    if (-not (Test-Command 'winget')) {
        Stop-Setup ($tool.Command + ' が見つかりません。winget も使えないため、README.md の「使い方」を見て、手で入れてください。')
    }
    Write-Host ('  ' + $tool.Command + '：入れます（確認が出たら、内容を読んで答えてください）')
    winget install --exact --id $tool.Id --source winget
    Update-Path
    if (-not (Test-Command $tool.Command)) {
        Stop-Setup ($tool.Command + ' を使えるようになりませんでした。この画面を閉じ、windows-setup.cmd をもう一度実行してください。')
    }
}

Write-Host ''
Write-Host '2/3 Python の部品を取得します（初回は数GBあり、時間がかかります）'
uv sync --no-dev
if ($LASTEXITCODE -ne 0) { Stop-Setup '部品を取得できませんでした。通信を確かめて、もう一度実行してください。' }

Write-Host ''
Write-Host '3/3 AIのモデルを取得します（約1.1GB）'
uv run --no-dev -m drum_transcriber.fetch
if ($LASTEXITCODE -ne 0) { Stop-Setup 'モデルを取得できませんでした。通信を確かめて、もう一度実行してください。' }

Write-Host ''
uv run --no-dev -m drum_transcriber.measure
if ($LASTEXITCODE -ne 0) { Stop-Setup '部品を読み込めませんでした。上に出ている内容を確かめてください。' }
Write-Host ''
Write-Host '準備ができました。' -ForegroundColor Green
Write-Host '  使うとき　：windows-start.cmd をダブルクリック'
Write-Host '  速さの確認：windows-check.cmd に、曲のファイルを重ねて放す'
