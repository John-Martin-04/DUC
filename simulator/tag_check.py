"""Check that HEAD is the commit a tag points to and that tracked files have no uncommitted changes.

The same check as harnessv2/rq1_test.py: HEAD and the tag are read from the .git folder itself, so it
works where git is not usable; git status is used for uncommitted changes when git is usable, and
otherwise that part is reported as not checked. Exit 0 if the run may start, 1 if not.
Used by sim_rq2_grid.sh in test mode:  python simulator/tag_check.py rq2-test
"""
from __future__ import annotations

import subprocess
import sys
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def git_dir() -> Path | None:
    g = REPO / ".git"
    if g.is_file():                                   # worktree: "gitdir: <path>"
        g = (REPO / g.read_text().split(":", 1)[1].strip()).resolve()
    return g if g.is_dir() else None


def packed_refs(g: Path) -> dict[str, list[str]]:
    out, last = {}, None
    f = g / "packed-refs"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("^") and last:         # peeled commit of the annotated tag above
                out[last].append(line[1:].strip())
                continue
            sha, ref = line.split(" ", 1)
            out[ref.strip()] = [sha]
            last = ref.strip()
    return out


def resolve(g: Path, ref: str) -> list[str]:
    loose = g / ref
    if loose.is_file():
        return [loose.read_text().strip()]
    return packed_refs(g).get(ref, [])


def peel(g: Path, sha: str) -> str | None:
    """The commit an annotated tag object points to, if the object is stored loose."""
    f = g / "objects" / sha[:2] / sha[2:]
    if not f.exists():
        return None
    raw = zlib.decompress(f.read_bytes())
    if raw.startswith(b"tag "):
        for line in raw.split(b"\0", 1)[1].decode(errors="replace").splitlines():
            if line.startswith("object "):
                return line.split()[1]
    return None


def run_git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", "--no-optional-locks", "-c", "safe.directory=*", "-c", "core.filemode=false",
                            "-C", str(REPO), *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "rq2-test"
    g = git_dir()
    if g is None:
        print(f"  commit         FAIL: no .git folder in {REPO}")
        return 1
    head = (g / "HEAD").read_text().strip()
    commit = (resolve(g, head[5:]) or [head])[0] if head.startswith("ref: ") else head
    cands = set(resolve(g, f"refs/tags/{tag}"))
    cands |= {p for p in (peel(g, c) for c in list(cands)) if p}
    rev = run_git("rev-parse", f"{tag}^{{commit}}")
    if rev:
        cands.add(rev.strip())
    ok = True
    print(f"  commit         {commit[:7]}")
    if commit in cands:
        print(f"  tag {tag}   OK: points to this commit")
    elif cands:
        print(f"  tag {tag}   FAIL: points to another commit. If no test run started from it, move it in "
              f"PowerShell:  git tag -f {tag}  then  git push -f origin {tag}")
        ok = False
    else:
        print(f"  tag {tag}   FAIL: not found. In PowerShell, after committing:  git tag {tag}  then  "
              f"git push origin {tag}")
        ok = False
    status = run_git("status", "--porcelain", "--untracked-files=no")
    if status is None:
        print("  uncommitted    not checked (git not usable here); make sure GitHub Desktop shows no changes")
    else:
        dirty = [x for x in status.splitlines() if x.strip()]
        if dirty:
            print("  uncommitted    FAIL: tracked files differ from the commit:")
            for x in dirty[:15]:
                print(f"                   {x}")
            ok = False
        else:
            print("  uncommitted    OK: no changes to tracked files")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
