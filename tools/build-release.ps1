# Compile noiseCanceller.exe pour une Release : CRT statique, et chemins de compilation masqués
# (sinon le dossier utilisateur apparaît dans les messages d'erreur intégrés à l'exe).
$root = Split-Path $PSScriptRoot -Parent
$env:RUSTFLAGS = "-C target-feature=+crt-static --remap-path-prefix=$env:USERPROFILE=~ --remap-path-prefix=$root=nc"
cargo build --release --manifest-path "$root\app\Cargo.toml"
if ($LASTEXITCODE -eq 0) { Write-Host "OK : $root\app\target\release\noiseCanceller.exe" }
