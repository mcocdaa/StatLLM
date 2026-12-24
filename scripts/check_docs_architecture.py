#!/usr/bin/env python3
"""Mechanical CI guard for the Four-Layer Repo Documentation Architecture."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
AGENTS_MAX_BYTES = 6144
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
SKIP_PREFIXES = ("http://", "https://", "mailto:", "file://", "#")
errors: list[str] = []


def resolve_links(md: Path) -> set[Path]:
    out: set[Path] = set()
    for raw in LINK_RE.findall(md.read_text(encoding="utf-8")):
        href = raw.strip().split()[0].split("#", 1)[0]
        if href and not href.startswith(SKIP_PREFIXES):
            target = (md.parent / href).resolve()
            if not target.exists():
                errors.append(f"broken relative link in {md.relative_to(ROOT)}: {raw}")
            out.add(target)
    return out


agents = ROOT / "AGENTS.md"
ledger = ROOT / "docs/README.md"
claude = ROOT / "CLAUDE.md"

if not ledger.exists():
    sys.exit("FAIL: missing docs/README.md")

if not agents.exists():
    errors.append("missing AGENTS.md")
else:
    size = agents.stat().st_size
    if size > AGENTS_MAX_BYTES:
        errors.append(f"AGENTS.md exceeds byte cap ({size} B > {AGENTS_MAX_BYTES} B)")
    if ledger.resolve() not in resolve_links(agents):
        errors.append("AGENTS.md does not link to docs/README.md")

if claude.exists() or claude.is_symlink():
    if claude.resolve() != agents.resolve():
        errors.append("CLAUDE.md must symlink to AGENTS.md")

indexed = resolve_links(ledger)
ledger_text = ledger.read_text(encoding="utf-8")
if "Authority: user-approved" not in ledger_text:
    errors.append("docs/README.md missing User-Approved Anchors section (Authority: user-approved)")

design_rels = subprocess.check_output(
    ["git", "ls-files", "--cached", "--others", "--exclude-standard", "docs/designs/*.md"],
    cwd=ROOT,
    text=True,
).splitlines()
design_rels = sorted(set(design_rels))

if not design_rels:
    errors.append("no design documents found under docs/designs/*.md")

for rel in design_rels:
    doc = (ROOT / rel).resolve()
    if not doc.exists():
        continue
    if doc not in indexed:
        errors.append(f"orphan design doc not linked in docs/README.md: {rel}")
    head = "\n".join(doc.read_text(encoding="utf-8").splitlines()[:10])
    if "Status:" not in head or "Authority:" not in head:
        errors.append(f"missing Status:/Authority: metadata in first 10 lines: {rel}")
    resolve_links(doc)

if errors:
    sys.exit("FAIL:\n- " + "\n- ".join(errors))

print(
    f"OK: AGENTS.md ({agents.stat().st_size} B <= {AGENTS_MAX_BYTES} B), "
    f"docs/README.md, and {len(design_rels)} design doc(s) verified"
)
