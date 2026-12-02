# -*- coding: utf-8 -*-
"""diff_core.py -- textual check that lppfg_core.py matches the original source
for the shared region (configuration .. step_lppfg), ignoring blank lines and
lines that only differ by inline comments. Usage: python diff_core.py <orig path>"""
import difflib, re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
orig_path = sys.argv[1]


def norm(line):
    line = line.split("#")[0].rstrip()
    return re.sub(r"\s+", "", line) if line.strip() else None


orig = open(orig_path, encoding="utf-8").read().splitlines()
mine = open(os.path.join(HERE, "lppfg_core.py"), encoding="utf-8").read().splitlines()

o_start = next(i for i, l in enumerate(orig) if l.startswith("FIELD      = 120.0"))
o_end = next(i for i, l in enumerate(orig) if l.startswith("# ---------------- baselines"))
m_start = next(i for i, l in enumerate(mine) if l.startswith("FIELD      = 120.0"))
m_end = next(i for i, l in enumerate(mine) if l.startswith("# ---------------- reference episode runner"))
a = [norm(l) for l in orig[o_start:o_end]]
b = [norm(l) for l in mine[m_start:m_end]]
a = [x for x in a if x]; b = [x for x in b if x]
diff = [d for d in difflib.unified_diff(a, b, lineterm="", n=0) if not d.startswith(("---", "+++", "@@"))]
print("original normalized statements: %d ; copy: %d" % (len(a), len(b)))
if diff:
    print("DIFFERENCES:")
    for d in diff:
        print("  ", d)
else:
    print("IDENTICAL (modulo whitespace and comments)")
sys.exit(1 if diff else 0)
