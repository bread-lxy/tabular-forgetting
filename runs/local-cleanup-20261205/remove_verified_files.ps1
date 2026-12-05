$ErrorActionPreference = 'Stop'
$workspaceRoot = (Resolve-Path -LiteralPath 'C:\Users\lixue\Documents\ChatGPT\nanotabpfn').Path.TrimEnd('\')
$workspacePrefix = $workspaceRoot + '\'
$auditPath = Join-Path $workspaceRoot 'runs/local-cleanup-20261205/pre-delete-audit.json'
$audit = Get-Content -LiteralPath $auditPath -Raw | ConvertFrom-Json
if ($audit.state -ne 'verified_before_deletion') { throw 'A verified recovery audit is required' }
$targets = @(
    'scratch/official-comparison-20261204/tfm-playground-official-classifier.pth',
    'runs/public-evaluation-20261204/public-reference-20261204',
    'runs/public-evaluation-20261204/public-preflight-20261204',
    'runs/public-evaluation-20261204/deployment/remote-results.tar.gz',
    'runs/public-evaluation-20261204/deployment/input-data.tar.gz',
    'runs/public-evaluation-20261204/deployment/source.tar.gz',
    '.cache/uv/wheels-v6/url/342c3f66d7443cc2',
    '.cache/uv/wheels-v6/url/f212e576572f7af5',
    'runs/delivery-public-20261204/public-checkpoint-evaluation-20261204.tar.gz'
)
$expected = @{}
foreach ($record in $audit.files) { $expected[$record.path] = $record }
$resolvedTargets = @()
$checked = @{}
foreach ($relative in $targets) {
    $full = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $relative))
    if (-not $full.StartsWith($workspacePrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Target outside workspace: $full"
    }
    $item = Get-Item -LiteralPath $full -Force
    $ancestor = $item
    while ($ancestor -and $ancestor.FullName.StartsWith($workspaceRoot, [StringComparison]::OrdinalIgnoreCase)) {
        if ($ancestor.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point: $($ancestor.FullName)" }
        if ($ancestor.PSIsContainer) { $ancestor = $ancestor.Parent } else { $ancestor = $ancestor.Directory }
    }
    $contents = if ($item.PSIsContainer) { @(Get-ChildItem -LiteralPath $full -Recurse -Force) } else { @($item) }
    foreach ($child in $contents) {
        if ($child.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point: $($child.FullName)" }
        if ($child.PSIsContainer) { continue }
        $key = $child.FullName.Substring($workspacePrefix.Length).Replace('\', '/')
        if (-not $expected.ContainsKey($key)) { throw "Unreviewed file: $key" }
        $hash = (Get-FileHash -LiteralPath $child.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $expected[$key].sha256 -or $child.Length -ne $expected[$key].bytes) { throw "File changed: $key" }
        $checked[$key] = $true
    }
    $resolvedTargets += $full
}
if ($checked.Count -ne $audit.file_count) { throw 'Removal coverage differs from recovery audit' }
foreach ($property in $audit.protected_files.PSObject.Properties) {
    $hash = (Get-FileHash -LiteralPath (Join-Path $workspaceRoot $property.Name) -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $property.Value) { throw "Protected input changed: $($property.Name)" }
}
foreach ($full in $resolvedTargets) {
    Remove-Item -LiteralPath $full -Recurse -Force
    if (Test-Path -LiteralPath $full) { throw "Removal incomplete: $full" }
    Write-Output "REMOVED $full"
}
$protected = @{}
foreach ($property in $audit.protected_files.PSObject.Properties) {
    $hash = (Get-FileHash -LiteralPath (Join-Path $workspaceRoot $property.Name) -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $property.Value) { throw "Protected input changed: $($property.Name)" }
    $protected[$property.Name] = $hash
}
$result = [ordered]@{
    completed_at = [DateTimeOffset]::Now.ToOffset([TimeSpan]::FromHours(8)).ToString('o')
    completed = $true
    deleted_files = $checked.Count
    deleted_file_bytes = $audit.bytes
    removed_paths = $targets
    recovery_audit = 'runs/local-cleanup-20261205/pre-delete-audit.json'
    protected_files_unchanged = $protected
    remote_files_modified = $false
}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $workspaceRoot 'runs/local-cleanup-20261205/completion.json') -Encoding utf8
$result | ConvertTo-Json -Depth 5
