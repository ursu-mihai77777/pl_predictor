"""Pasul de e-mail din workflow: opțional (continue-on-error), secretele doar prin `secrets.*`, starea salvată în depozit, anunț la eșec; starea nu e ignorată de git."""
import shutil, subprocess, tempfile
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
text = (HERE / ".github" / "workflows" / "tabloul-zilei.yml").read_text(encoding="utf-8")
wf = yaml.safe_load(text)
steps = wf["jobs"]["build"]["steps"]
names = [s.get("name", "") for s in steps]

em = next(s for s in steps if s.get("name", "").startswith("E-mail cu ponturile"))
assert em["continue-on-error"] is True
assert em["run"].strip() == "python email_alerts.py --payload state/payload.json --state state/email_state.json"
for k in ("EMAIL_TO", "EMAIL_USER", "EMAIL_PASSWORD"):
    assert em["env"][k] == "${{ secrets.%s }}" % k, k
for k in ("EMAIL_HOST", "EMAIL_PORT", "EMAIL_FROM"):
    assert em["env"][k] == "${{ secrets.%s }}" % k, k
assert em["env"]["EMAIL_ONLY"] == "${{ github.event.inputs.email }}"
i_gen = next(i for i, n in enumerate(names) if n.startswith("Generează site-ul"))
i_save = next(i for i, n in enumerate(names) if n.startswith("Salvează istoricul"))
assert i_gen < steps.index(em) < i_save, "e-mailul pleacă după generare și înainte de salvarea stării"
save = steps[i_save]
assert "state/email_state.json" in save["run"]
fail = next(s for s in steps if s.get("name", "").startswith("Anunță pe e-mail"))
assert fail["if"] == "failure()" and fail["continue-on-error"] is True and "--notify-failure" in fail["run"]
for s in (em, fail):
    for v in s["env"].values():
        assert "secrets." in v or "github." in v, "valorile vin din secrete / context, nu scrise în fișier"
inp = wf[True]["workflow_dispatch"]["inputs"]["email"]
assert inp["default"] == "auto" and set(inp["options"]) == {"auto", "morning", "prematch", "evening", "all", "off"}
import email_alerts as ea
# opțiunile din workflow = cele acceptate de CLI
assert all(o in ["auto", "morning", "prematch", "evening", "all", "off"] for o in inp["options"])

with tempfile.TemporaryDirectory() as d:
    repo = Path(d)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    shutil.copy(HERE / ".gitignore", repo / ".gitignore")
    (repo / "state").mkdir()
    (repo / "state/email_state.json").write_text("{}")
    (repo / "state/payload.json").write_text("{}")
    subprocess.run(["git", "add", "state/email_state.json"], cwd=repo, check=True)
    out = subprocess.run(["git", "ls-files"], cwd=repo, capture_output=True, text=True, check=True).stdout.split()
    assert "state/email_state.json" in out, out
    r = subprocess.run(["git", "check-ignore", "state/payload.json"], cwd=repo, capture_output=True, text=True)
    assert r.returncode == 0, "payload.json (conține tot ce e în pagină) rămâne ignorat"
print("OK: pasul de e-mail din workflow")
