"""Test (fără rețea) pentru european_cups.fetch_text: cache pozitiv, cache negativ (404) cu expirare, copie veche la re-descărcare eșuată, erori propagate."""
import os
import tempfile
import time
from pathlib import Path
from unittest import mock

import requests

import european_cups as ec


class R:
    def __init__(self, code, text=""):
        self.status_code, self.text, self.encoding = code, text, None

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")


with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    calls = []
    def get_factory(code, text=""):
        def get(url, timeout=0):
            calls.append(url); return R(code, text)
        return get
    with mock.patch.object(ec, "_cache_dir", lambda: d):
        # 1. 404: None, apoi nu mai cere (cache negativ)
        with mock.patch.object(ec.requests, "get", get_factory(404)):
            assert ec.fetch_text("u/a.txt", "a.txt") is None and len(calls) == 1
            assert ec.fetch_text("u/a.txt", "a.txt") is None and len(calls) == 1, "al doilea apel nu cere iar"
            assert (d / "a.txt.404").exists() and not (d / "a.txt").exists()
        # 2. expirare: după NEGATIVE_CACHE_H ore se cere din nou și, dacă acum există, se salvează și marcajul dispare
        old = time.time() - (ec.NEGATIVE_CACHE_H + 1) * 3600
        os.utime(d / "a.txt.404", (old, old))
        with mock.patch.object(ec.requests, "get", get_factory(200, "salut")):
            assert ec.fetch_text("u/a.txt", "a.txt") == "salut" and len(calls) == 2
        assert (d / "a.txt").read_text() == "salut" and not (d / "a.txt.404").exists()
        # 3. cache pozitiv: nu cere
        with mock.patch.object(ec.requests, "get", get_factory(500)):
            assert ec.fetch_text("u/a.txt", "a.txt") == "salut" and len(calls) == 2
            # 4. refresh eșuat (429) cu copie în cache -> copia; fără copie -> eroarea se propagă
            assert ec.fetch_text("u/a.txt", "a.txt", refresh=True) == "salut" and len(calls) == 3
            try:
                ec.fetch_text("u/b.txt", "b.txt")
                raise SystemExit("eroarea de rețea trebuie să se propage când nu există copie")
            except requests.HTTPError:
                pass
        # 5. refresh reușit înlocuiește copia
        with mock.patch.object(ec.requests, "get", get_factory(200, "nou")):
            assert ec.fetch_text("u/a.txt", "a.txt", refresh=True) == "nou"
        assert (d / "a.txt").read_text() == "nou"
        # 6. fișierul de 404 nu e confundat cu un fișier de date (nume diferit)
        with mock.patch.object(ec.requests, "get", get_factory(404)):
            assert ec.fetch_text("u/c.txt", "c.txt") is None
        assert sorted(p.name for p in d.iterdir()) == ["a.txt", "c.txt.404"]
print("TOATE TESTELE fetch_text (cache pozitiv + negativ) AU TRECUT")
