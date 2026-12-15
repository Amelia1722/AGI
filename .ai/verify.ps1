param(
    [string]$TestPath = "tests/test_smoke.py"
)

$ErrorActionPreference = "Continue"

$output = & python -m pytest -q --tb=short $TestPath 2>&1
$exitCode = $LASTEXITCODE

if ($null -ne $output) {
    $output | Select-Object -Last 40 | ForEach-Object { Write-Output $_ }
}

exit $exitCode
