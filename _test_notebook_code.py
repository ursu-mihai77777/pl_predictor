"""
Test offline pentru instalarea codului din site_colab.ipynb (Pasul 1) și pentru importul din Pasul 4, într-o sesiune «murdară»:
  * o copie veche a proiectului în același folder rădăcină, mai aproape de rădăcină decât cea nouă (aranjament plat, de pildă din fișiere puse de mână în Drive);
  * o altă copie veche într-un director din sys.path (ca fișierele încărcate de mână în /content);
  * un modul `build_site` vechi deja importat în sesiune.
Înainte de reparație, Pasul 1 alegea «cel mai scurt build_site.py» din Drive (copia veche) și Pasul 4 se oprea cu «build_site din această sesiune e codul VECHI».
Nu rulează construirea paginii (asta o face _test_pipeline_e2e / testul uscat al notebook-ului), doar instalarea și importul.
Rulează: python build_site_notebook.py && python _test_notebook_code.py
"""
import inspect
import os
import sys
import tempfile
import types
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
nb = nbformat.read(str(HERE / "site_colab.ipynb"), as_version=4)
cells = [c.source for c in nb.cells if c.cell_type == "code"]
code_cell = next(c for c in cells if c.startswith("#@title Codul proiectului"))
step1 = next(c for c in cells if c.startswith("USE_DRIVE = True"))
step4 = next(c for c in cells if "build_site.build(" in c and "importlib" in c)
step4_head = step4.split("DAYS_BACK")[0]          # doar importul și garda

OLD = 'def build(out, days_back=60, days_ahead=14, fdorg_key=None, offline=False):\n    raise RuntimeError("COD VECHI")\n'
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    root = td / "drive" / "pl_predictor"
    root.mkdir(parents=True)
    (root / "build_site.py").write_text(OLD)                       # copie veche, plată
    (td / "content").mkdir()
    (td / "content" / "build_site.py").write_text(OLD)             # copie veche în calea de import
    sys.path.insert(0, str(td / "content"))
    stale = types.ModuleType("build_site")
    stale.__file__ = str(td / "content" / "build_site.py")
    exec(OLD, stale.__dict__)
    sys.modules["build_site"] = stale                              # deja importat în sesiune

    ns = {"__name__": "__main__"}
    exec(compile(code_cell, "cod", "exec"), ns)
    s1 = step1.replace("USE_DRIVE = True", "USE_DRIVE = False").replace("/content/pl_predictor_unzipped", str(root))
    cwd0 = os.getcwd()
    try:
        exec(compile(s1, "pasul1", "exec"), ns)
        project = Path(ns["PROJECT_DIR"])
        assert project == root / "pl_predictor", project
        assert (project / "build_site.py").read_text() != OLD, "s-a instalat codul nou"
        assert sys.path[0] == str(project), sys.path[:3]
        assert str(td / "content") not in sys.path, "copia veche din calea de import trebuie scoasă"
        exec(compile(step4_head, "pasul4", "exec"), ns)
        bs = ns["build_site"]
        assert Path(bs.__file__).resolve().parent == project.resolve(), bs.__file__
        params = inspect.signature(bs.build).parameters
        assert all(p in params for p in ("euro_fetch", "odds_api_key", "simulate")), list(params)
        # a doua rulare, fără schimbări: nu reinstalează, tot cod nou
        exec(compile(s1, "pasul1b", "exec"), ns)
        exec(compile(step4_head, "pasul4b", "exec"), ns)
        assert Path(ns["build_site"].__file__).resolve().parent == project.resolve()
    finally:
        os.chdir(cwd0)
print("TOATE TESTELE notebook_code AU TRECUT")
