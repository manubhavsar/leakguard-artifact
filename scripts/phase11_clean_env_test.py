#!/usr/bin/env python3
"""Phase 11: prove the project installs and imports in a clean environment.

The previous version of this project shipped a script with an unimported
`kagglehub` call that crashed on first run. This test exists so that class of
bug cannot ship again: it builds a fresh virtualenv from requirements.txt alone,
then imports every script and checks every declared entry point parses.

It does NOT run the pipelines — those need credentials and hours. It checks the
thing that actually breaks for a new user: a missing dependency that the
development environment happened to have.

Run:  python scripts/phase11_clean_env_test.py
"""
from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "phase11"

STDLIB = set(sys.stdlib_module_names)
# import name -> distribution name, where they differ
ALIASES = {"sklearn": "scikit-learn", "yaml": "pyyaml", "PIL": "pillow",
           "cv2": "opencv-python", "docx": "python-docx",
           "vaderSentiment": "vadersentiment", "google": "google-genai",
           "sentence_transformers": "sentence-transformers",
           "faster_whisper": "faster-whisper", "fitz": "pymupdf"}
# imported inside try/except with a documented fallback, so absence is handled
OPTIONAL = {"kaggle_secrets", "faster_whisper", "opensmile", "soundfile",
            "fastapi", "uvicorn", "joblib", "docx"}


def top_imports(path: pathlib.Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError:
        return {"<SYNTAX ERROR>"}
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    scripts = sorted(list((ROOT / "scripts").glob("*.py")) +
                     list((ROOT / "backend").glob("*.py")))
    local = {p.stem for p in scripts}

    req_txt = (ROOT / "requirements.txt").read_text()
    declared = {l.split("==")[0].strip().lower().replace("_", "-")
                for l in req_txt.splitlines() if l.strip() and "==" in l}

    print(f"{len(scripts)} scripts, {len(declared)} pinned requirements\n")

    # ---- 1. syntax + undeclared third-party imports ----
    problems, needed = [], set()
    for p in scripts:
        mods = top_imports(p)
        if "<SYNTAX ERROR>" in mods:
            problems.append({"script": p.name, "issue": "syntax error"})
            continue
        for m in sorted(mods):
            if m in STDLIB or m in local or m.startswith("_"):
                continue
            dist = ALIASES.get(m, m).lower().replace("_", "-")
            needed.add(dist)
            if dist not in declared and m not in OPTIONAL:
                problems.append({"script": p.name, "issue": "not in requirements",
                                 "import": m, "distribution": dist})
    print("--- 1. undeclared imports ---")
    print(f"  third-party imports used: {len(needed)}")
    if problems:
        for x in problems:
            print(f"  MISSING  {x['script']:<38} {x.get('import','')} "
                  f"-> {x.get('distribution','')}")
    else:
        print("  none — every third-party import is pinned or documented optional")

    # ---- 2. clean venv install ----
    print("\n--- 2. clean virtualenv from requirements.txt ---")
    with tempfile.TemporaryDirectory() as td:
        venv = pathlib.Path(td) / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
        py = venv / "bin" / "python"
        r = subprocess.run([str(py), "-m", "pip", "install", "-q",
                            "-r", str(ROOT / "requirements.txt")],
                           capture_output=True, text=True)
        install_ok = r.returncode == 0
        print(f"  pip install: {'OK' if install_ok else 'FAILED'}")
        if not install_ok:
            print("   ", r.stderr[-400:])

        # ---- 3. every script imports cleanly in that venv ----
        print("\n--- 3. import every script in the clean venv ---")
        import_results = []
        for p in scripts:
            code = (f"import sys; sys.path[:0]=[{str(ROOT/'scripts')!r},"
                    f"{str(ROOT/'backend')!r}]\n"
                    f"import importlib; importlib.import_module({p.stem!r})")
            rr = subprocess.run([str(py), "-c", code], capture_output=True,
                                text=True, timeout=180)
            ok = rr.returncode == 0
            first = ""
            if not ok:
                lines = [l for l in rr.stderr.strip().splitlines() if l.strip()]
                first = lines[-1][:150] if lines else ""
            import_results.append({"script": p.name, "ok": ok, "error": first})
            print(f"  {'OK  ' if ok else 'FAIL'} {p.name}"
                  + ("" if ok else f"   {first}"))

    n_ok = sum(1 for x in import_results if x["ok"])
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_scripts": len(scripts),
        "n_requirements_pinned": len(declared),
        "undeclared_imports": problems,
        "clean_install_ok": install_ok,
        "imports_ok": n_ok, "imports_failed": len(import_results) - n_ok,
        "results": import_results,
        "note": ("Checks installability and importability from requirements.txt "
                 "alone. Does not execute pipelines, which need credentials and "
                 "hours; it targets the failure a new user actually hits."),
    }
    (OUT / "clean_env_test.json").write_text(json.dumps(report, indent=2))
    print(f"\n{'='*56}")
    print(f"  clean install       {'OK' if install_ok else 'FAILED'}")
    print(f"  scripts importing   {n_ok}/{len(scripts)}")
    print(f"  undeclared imports  {len(problems)}")
    print(f"\nwrote {(OUT/'clean_env_test.json').relative_to(ROOT)}")
    return 0 if (install_ok and n_ok == len(scripts) and not problems) else 1


if __name__ == "__main__":
    sys.exit(main())
