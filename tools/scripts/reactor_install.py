"""Install Reactor (Fusion/Resolve) atoms without the GUI and without GitLab API rate limits.

Does exactly what Reactor's InstallAtom() does - resolves Dependencies, copies the atom's Deploy files
(common + Windows + Resolve + version-specific) into Reactor:/Deploy/ and records the atom in
Reactor:/Deploy/Atoms/Reactor/ so the Reactor window shows it as installed - but fetches the files with one
sparse git checkout instead of hundreds of API calls.

  python reactor_install.py list [--grep glow]          catalog of available atoms
  python reactor_install.py install com.MuseVFX.XGlow com.Millolab.FastExpoGlow ...
  python reactor_install.py installed
Atoms with an InstallScript are skipped (they need Reactor's own permission dialog) and reported.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from lupa import LuaRuntime, lua_type

REACTOR = Path(r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Fusion\Reactor")
ATOMS = REACTOR / "Atoms" / "Reactor"
DEPLOY = REACTOR / "Deploy"
INSTALLED = DEPLOY / "Atoms" / "Reactor"
ROOT = Path(os.environ.get("VIDEOSTUDIO_HOME", Path(__file__).resolve().parents[2]))
REPO = ROOT / "tools" / "reactor-repo"
APP_VERSION = 21.1
lua = LuaRuntime(unpack_returned_tuples=True)
lua.execute("function Atom(t) return t end")


def to_py(v):
    if lua_type(v) == "table":
        keys = list(v.keys())
        if keys and all(isinstance(k, int) for k in keys) and sorted(keys) == list(range(1, len(keys) + 1)):
            return [to_py(v[k]) for k in sorted(keys)]
        return {k: to_py(v[k]) for k in keys}
    return v


def load_atom(path):
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    try:
        return to_py(lua.execute("return " + txt)), txt
    except Exception as e:
        return None, txt


def catalog():
    out = {}
    for f in sorted(ATOMS.glob("*.atom")):
        a, _ = load_atom(f)
        if a:
            a["ID"] = f.stem
            out[f.stem] = a
    return out


def deploy_files(tbl, prefix=""):
    """Mirror of Reactor's GetDeployFiles for Windows + Resolve + APP_VERSION. Returns (ok, [(remote, local)])."""
    files, ok = [], True
    found = {"plat": False, "app": False, "ver": False}
    this = {"plat": False, "app": False, "ver": False}
    items = tbl.items() if isinstance(tbl, dict) else enumerate(tbl, 1)
    for k, v in items:
        if isinstance(k, str):
            if k in ("Windows", "Mac", "Linux"):
                found["plat"] = True
                if k == "Windows":
                    this["plat"] = True; o, f = deploy_files(v, prefix + k + "/"); ok &= o; files += f
            elif k in ("Fusion", "Resolve", "StudioPlayer"):
                found["app"] = True
                if k == "Resolve":
                    this["app"] = True; o, f = deploy_files(v, prefix + k + "/"); ok &= o; files += f
            elif k.startswith("v"):
                found["ver"] = True
                s = k[1:]
                m = re.match(r"^([\d.]+)([+-]?)$", s)
                if m:
                    n = float(m.group(1))
                    hit = APP_VERSION >= n if m.group(2) == "+" else APP_VERSION <= n if m.group(2) == "-" else APP_VERSION == n
                    if hit:
                        this["ver"] = True; o, f = deploy_files(v, prefix + k + "/"); ok &= o; files += f
        else:
            files.append((prefix + v, v))
    for key in found:
        if found[key] and not this[key]:
            ok = False
    return ok, files


def resolve_deps(ids, cat, seen=None):
    seen = seen if seen is not None else []
    for i in ids:
        i = i.split("/")[-1]
        if i in seen:
            continue
        a = cat.get(i)
        if not a:
            print(f"  ! unknown atom {i}"); continue
        resolve_deps(a.get("Dependencies") or [], cat, seen)
        seen.append(i)
    return seen


def ensure_repo(paths):
    if not REPO.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://gitlab.com/WeSuckLess/Reactor.git", str(REPO)], check=True)
    cur = subprocess.run(["git", "-C", str(REPO), "sparse-checkout", "list"], capture_output=True, text=True).stdout.split()
    want = sorted(set(cur) | set(paths))
    subprocess.run(["git", "-C", str(REPO), "sparse-checkout", "set", "--no-cone"] + want, check=True)


def install(ids):
    cat = catalog()
    order = resolve_deps(ids, cat)
    plan, skipped = [], []
    for i in order:
        a = cat[i]
        if a.get("Disabled") or a.get("Collection"):
            skipped.append((i, "disabled/collection")); continue
        if a.get("InstallScript"):
            skipped.append((i, "needs InstallScript - install it from the Reactor window")); continue
        ok, files = deploy_files(a.get("Deploy") or [])
        if not ok or not files:
            skipped.append((i, "not available for Windows/Resolve 21")); continue
        plan.append((i, files))
    if not plan:
        print("nothing to install", skipped); return
    ensure_repo([f"/Atoms/{i}/" for i, _ in plan])
    INSTALLED.mkdir(parents=True, exist_ok=True)
    for i, files in plan:
        n = 0
        for remote, local in files:
            src = REPO / "Atoms" / i / remote
            dst = DEPLOY / local
            if not src.exists():
                print(f"  ! missing in repo: {i}/{remote}"); continue
            head = src.read_bytes()[:60]
            if head.startswith(b"version https://git-lfs"):
                print(f"  ! LFS file not downloaded: {remote}"); continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst); n += 1
        _, txt = load_atom(ATOMS / f"{i}.atom")
        (INSTALLED / f"{i}.atom").write_text(txt, encoding="utf-8")
        print(f"  installed {cat[i].get('Name', i):<32} {n}/{len(files)} files  ({cat[i].get('Category')})")
    for i, why in skipped:
        print(f"  skipped {i}: {why}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("list"); l.add_argument("--grep")
    i = sub.add_parser("install"); i.add_argument("ids", nargs="+")
    sub.add_parser("installed")
    a = ap.parse_args()
    if a.cmd == "list":
        for k, v in sorted(catalog().items(), key=lambda kv: (kv[1].get("Category", ""), kv[1].get("Name", ""))):
            desc = re.sub(r"<[^>]+>", " ", str(v.get("Description", ""))); desc = re.sub(r"\s+", " ", desc).strip()[:110]
            line = f"{v.get('Category', ''):<34} {v.get('Name', ''):<34} {k:<48} {'[script]' if v.get('InstallScript') else ''} {desc}"
            if not a.grep or re.search(a.grep, line, re.I):
                print(line)
    elif a.cmd == "install":
        install(a.ids)
    else:
        for f in sorted(INSTALLED.glob("*.atom")):
            print(f.stem)


if __name__ == "__main__":
    main()
