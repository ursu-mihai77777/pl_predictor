"""Cache-ul The Odds API nu trebuie să ajungă în depozitul public; trebuie să treacă între rulări prin actions/cache."""
import shutil, subprocess, sys, tempfile
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
wf = yaml.safe_load((HERE / ".github" / "workflows" / "tabloul-zilei.yml").read_text(encoding="utf-8"))
steps = wf["jobs"]["build"]["steps"]

cache = [s for s in steps if str(s.get("uses", "")).startswith("actions/cache@")]
assert len(cache) == 1, "trebuie exact un pas actions/cache"
c = cache[0]
paths = c["with"]["path"].split()
assert paths == ["state/history/odds_api_cache.json", "state/history/odds_log_api.csv"], paths
assert "${{ github.run_id }}" in c["with"]["key"] and c["with"]["restore-keys"].strip().startswith("odds-cache-")
names = [s.get("name", "") for s in steps]
i_cache = next(i for i, s in enumerate(steps) if s is c)
i_build = next(i for i, n in enumerate(names) if n.startswith("Generează site-ul"))
assert i_cache < i_build, "cache-ul trebuie restaurat ÎNAINTE de generare"
save = next(s for s in steps if "Salvează istoricul" in s.get("name", ""))
assert "odds_api_cache" not in save["run"] and "odds_log_api" not in save["run"]  # nu se adaugă explicit; oricum sunt ignorate

with tempfile.TemporaryDirectory() as d:
    repo = Path(d)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    shutil.copy(HERE / ".gitignore", repo / ".gitignore")
    (repo / "state" / "history").mkdir(parents=True)
    (repo / "state/history/odds_api_cache.json").write_text("{}")
    (repo / "state/history/odds_log_api.csv").write_text("mid,made_at\n")
    (repo / "state/history/odds_log.csv").write_text("mid,made_at\n")
    (repo / "state/history/ledger.json").write_text("{}")
    (repo / "state/history/availability_cache.json").write_text("{}")
    subprocess.run(["git", "add", "state/history"], cwd=repo, check=True)
    out = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True, check=True).stdout.split()
    assert "state/history/ledger.json" in out, out
    assert "state/history/odds_api_cache.json" not in out, out
    assert "state/history/availability_cache.json" not in out, out
    assert "state/history/odds_log_api.csv" not in out, "cotele The Odds API (jurnalul) nu intră în depozit"
    assert "state/history/odds_log.csv" in out, "jurnalul cotelor Bet365 rămâne în depozit"
print("OK: cache-ul de cote iese din depozit și trece prin actions/cache")
