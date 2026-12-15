"""Liste les crates Rust réellement liées dans noiseCanceller.exe et assemble leurs textes de licence."""
import json, subprocess, sys, pathlib

app = sys.argv[1]
out = pathlib.Path(sys.argv[2])
meta = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--format-version", "1", "--filter-platform", "x86_64-pc-windows-msvc",
     "--manifest-path", f"{app}/Cargo.toml"], encoding="utf-8"))
pkgs = {p["id"]: p for p in meta["packages"]}
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
root = meta["resolve"]["root"]

# dépendances normales seulement (pas build ni dev) : ce qui finit dans l'exe
seen, todo = set(), [root]
while todo:
    i = todo.pop()
    if i in seen:
        continue
    seen.add(i)
    for d in nodes[i]["deps"]:
        if any(k["kind"] is None for k in d["dep_kinds"]):
            todo.append(d["pkg"])

own = {"nc-app", "nc-core"}
crates = sorted((pkgs[i] for i in seen if pkgs[i]["name"] not in own), key=lambda p: p["name"])
lines, missing = [], []
for p in crates:
    lines.append(f"{p['name']} {p['version']} : {p.get('license') or p.get('license_file') or '?'}")
header = "\n".join(lines)

texts = []
for p in crates:
    d = pathlib.Path(p["manifest_path"]).parent
    files = sorted(f for f in d.iterdir() if f.is_file() and f.name.upper().startswith(("LICEN", "COPYING", "NOTICE")))
    if not files:
        missing.append(p["name"])
        continue
    for f in files:
        texts.append(f"=== {p['name']} {p['version']} : {f.name} ===\n{f.read_text(encoding='utf-8', errors='replace').strip()}\n")

out.write_text(
    "Rust libraries compiled into noiseCanceller.exe\n"
    "Bibliothèques Rust compilées dans noiseCanceller.exe\n\n" + header +
    "\n\n\nLicence texts / Textes des licences\n\n" + "\n".join(texts), encoding="utf-8")
print(len(crates), "crates;", "sans fichier de licence :", ", ".join(missing) or "aucune")
