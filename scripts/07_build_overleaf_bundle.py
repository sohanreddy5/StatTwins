#!/usr/bin/env python3
"""Step 7: Verify LaTeX bundle, anonymize code mirror, and package Overleaf ZIP."""

from __future__ import annotations

import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
ANON_DIR = ROOT / "anonymized_code"


def verify_latex(paper_dir: Path) -> list[str]:
    issues: list[str] = []
    main_tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    tables_tex = (paper_dir / "paper_tables.tex").read_text(encoding="utf-8") if (paper_dir / "paper_tables.tex").exists() else ""
    macros_tex = (paper_dir / "macros_results.tex").read_text(encoding="utf-8") if (paper_dir / "macros_results.tex").exists() else ""
    bib_tex = (paper_dir / "references.bib").read_text(encoding="utf-8")
    all_tex = main_tex + "\n" + tables_tex

    # 1. Strip comments before checks
    stripped = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in all_tex.splitlines())

    # 2. Double-blind anonymization check (generic markers + optional ANON_BLOCKLIST env var)
    generic_banned = ["/users/", "/home/", "@gmail.com", "@outlook.com", "orcid.org", "github.com/"]
    extra_banned = [t.strip().lower() for t in os.environ.get("ANON_BLOCKLIST", "").split(",") if t.strip()]
    for tok in generic_banned + extra_banned:
        if tok in stripped.lower():
            issues.append(f"ANONYMIZATION LEAK: found '{tok}' in LaTeX!")
    # Check anonymous repo doesn't accidentally leak \author{...} other than Anonymous Author(s)
    for am in re.finditer(r"\\author\{([^}]+)\}", stripped):
        if "anonymous" not in am.group(1).lower():
            issues.append(f"NON-ANONYMOUS AUTHOR: {am.group(1)}")

    # 3. Citations check
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_tex))
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", stripped):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cited_keys.add(k)
    missing_cites = sorted(cited_keys - bib_keys)
    if missing_cites:
        issues.append(f"MISSING BIB KEYS: {missing_cites}")

    # 4. Labels & refs check
    labels = set(re.findall(r"\\label\{([^}]+)\}", stripped))
    refs = set(re.findall(r"\\(?:ref|eqref|autoref|cref)\{([^}]+)\}", stripped))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        issues.append(f"MISSING LABELS FOR REFS: {missing_refs}")

    # 5. Figures check (supports \graphicspath{{figures/}})
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", stripped)
    for fg in figs:
        candidates = [
            paper_dir / fg,
            paper_dir / f"{fg}.pdf",
            paper_dir / "figures" / fg,
            paper_dir / "figures" / f"{fg}.pdf",
        ]
        if not any(fp.exists() for fp in candidates):
            issues.append(f"MISSING FIGURE: {fg}")

    # 6. Environment balance check (main.tex + tables.tex separately)
    for name, txt in [("main.tex", main_tex), ("paper_tables.tex", tables_tex)]:
        st = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in txt.splitlines())
        begins = re.findall(r"\\begin\{([^}]+)\}", st)
        ends = re.findall(r"\\end\{([^}]+)\}", st)
        stack: list[str] = []
        # Walk in order
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", st):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                if not stack or stack[-1] != env:
                    issues.append(f"ENV MISMATCH in {name}: unexpected \\end{{{env}}} (stack={stack[-3:]})")
                    break
                stack.pop()
        if stack:
            issues.append(f"UNCLOSED ENVS in {name}: {stack}")
        # Check brace balance
        no_esc = re.sub(r"\\[{}]", "", st)
        if no_esc.count("{") != no_esc.count("}"):
            issues.append(f"BRACE IMBALANCE in {name}: {{={no_esc.count('{')} vs }}={no_esc.count('}')}")

    # 7. Tabular column count sanity check
    for m in re.finditer(r"\\begin\{tabular\}\{([^}]+)\}(.*?)\\end\{tabular\}", tables_tex, flags=re.S):
        spec = re.sub(r"[^lcrpmXb]", "", re.sub(r"@\{[^}]*\}", "", m.group(1)))
        ncols = len(spec)
        body = m.group(2)
        for line in body.splitlines():
            ln = line.strip()
            if not ln or ln.startswith("\\toprule") or ln.startswith("\\midrule") or ln.startswith("\\bottomrule") or ln.startswith("\\cmidrule") or ln.startswith("%"):
                continue
            if "\\\\" in ln and "\\multicolumn" not in ln:
                cells = len(re.split(r"(?<!\\)&", ln.split("\\\\")[0]))
                if cells != ncols:
                    issues.append(f"TABULAR COL MISMATCH: expected {ncols}, got {cells} in '{ln[:60]}'")

    # 8. Custom macro check
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros_tex))
    for tok in ("\\mc", "\\hOne", "\\hTwo", "\\hThree", "\\hFour", "\\scale", "\\secAudit", "\\bestPair", "\\worstPair", "\\meanParse", "\\meanOverCorr", "\\meanSayDo", "\\nModels"):
        for use in re.findall(rf"({re.escape(tok)}[A-Za-z]*)", stripped):
            name = use[1:]
            if name not in defined:
                issues.append(f"UNDEFINED MACRO: {use}")

    # 9. Word count check
    words = len(re.findall(r"\b[A-Za-z]{2,}\b", re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", stripped)))
    print(f"LaTeX check stats: {len(cited_keys)} citations, {len(refs)} refs, {len(figs)} figures, {len(defined)} macros, ~{words} body words.")
    return issues


def build_overleaf_zip(paper_dir: Path) -> Path:
    zpath = paper_dir / "STATTWINS_KDD2027_DB_OVERLEAF.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ["main.tex", "paper_tables.tex", "macros_results.tex", "references.bib"]:
            fp = paper_dir / fn
            if fp.exists():
                zf.write(fp, arcname=fn)
        for fg in sorted((paper_dir / "figures").glob("*.pdf")):
            zf.write(fg, arcname=f"figures/{fg.name}")
    return zpath


def build_anonymized_code() -> None:
    if ANON_DIR.exists():
        shutil.rmtree(ANON_DIR)
    for sub in ["configs", "src", "scripts", "tests", "docs"]:
        shutil.copytree(ROOT / sub, ANON_DIR / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for fn in ["README.md", "LICENSE", "pyproject.toml", "requirements.txt"]:
        if (ROOT / fn).exists():
            shutil.copy2(ROOT / fn, ANON_DIR / fn)
    shutil.copytree(ROOT / "data" / "benchmark", ANON_DIR / "data" / "benchmark")
    shutil.copytree(ROOT / "data" / "audit", ANON_DIR / "data" / "audit")
    shutil.copytree(ROOT / "results" / "simulations", ANON_DIR / "results" / "simulations")
    if (ROOT / "results" / "analysis").exists():
        shutil.copytree(ROOT / "results" / "analysis", ANON_DIR / "results" / "analysis")
    if (ROOT / "results" / "runs").exists():
        shutil.copytree(ROOT / "results" / "runs", ANON_DIR / "results" / "runs")
    if (ROOT / "results" / "figures").exists():
        shutil.copytree(ROOT / "results" / "figures", ANON_DIR / "results" / "figures")


def main() -> None:
    issues = verify_latex(PAPER)
    if issues:
        print("VERIFICATION FAILED:")
        for it in issues:
            print("  -", it)
        sys.exit(1)
    zpath = build_overleaf_zip(PAPER)
    build_anonymized_code()
    print(f"VERIFIED cleanly! Overleaf ZIP: {zpath} ({zpath.stat().st_size // 1024} KB)")
    print(f"Clean anonymized code mirror: {ANON_DIR}")


if __name__ == "__main__":
    main()
