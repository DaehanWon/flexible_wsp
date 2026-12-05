#!/usr/bin/env python3
"""Remove comments and docstrings from the submitted code without changing what it does.

python3 strip_comments.py <tree_dir> [<tree_dir> ...]   (edits in place; prints a summary; exits 1 on any mismatch)

Python: every comment and every docstring is removed (a body left empty gets `pass`), except docstrings the code
itself reads through __doc__: of those only the part the code uses is kept. Each file is then checked: its syntax tree
must equal the original's with the same docstrings removed. YAML: comments removed; the loaded data must be equal.
"""
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

import yaml


def doc_targets(tree):
    out = []
    for owner in [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]:
        b = owner.body
        if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
            out.append((owner, b[0]))
    return out


def kept_docs(src, tree):
    """{owner name: replacement text or None (keep whole)} for docstrings read through __doc__"""
    keep = {}
    if re.search(r"(?<![\w.])__doc__\.split\(\"\\n\"\)\[0\]", src):
        keep["<module>"] = "first_line"
    elif re.search(r"(?<![\w.])__doc__\.split\(\"Rule:\"\)", src):
        keep["<module>"] = "whole"
    for m in re.finditer(r"(\w+)\.__doc__", src):
        keep[m.group(1)] = "whole"
    return keep


def strip_py(src):
    tree = ast.parse(src)
    keep = kept_docs(src, tree)
    lines = src.splitlines(keepends=True)
    drop, repl = set(), {}
    removed = []
    for owner, e in doc_targets(tree):
        name = "<module>" if isinstance(owner, ast.Module) else owner.name
        how = keep.get(name)
        if how == "whole":
            continue
        a, b = e.lineno, e.end_lineno
        before, after = lines[a - 1][:e.col_offset], lines[b - 1][e.end_col_offset:]
        if before.strip() or after.strip():
            raise ValueError(f"docstring shares a line (line {a})")
        indent = before
        if how == "first_line":
            first = e.value.value.strip().split("\n")[0].replace('"', "'")
            repl[a] = f'{indent}"""{first}"""\n'
            drop |= set(range(a + 1, b + 1))
            removed.append((owner, "first_line", first))
            continue
        removed.append((owner, "all", None))
        drop |= set(range(a, b + 1))
        if len(owner.body) == 1:
            repl[a] = f"{indent}pass\n"
            drop.discard(a)
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    for t in toks:
        if t.type != tokenize.COMMENT:
            continue
        r, c = t.start
        if r == 1 and t.string.startswith("#!"):
            continue
        if r in drop or r in repl:
            continue
        line = lines[r - 1]
        head = line[:c]
        if head.strip():
            lines[r - 1] = head.rstrip() + ("\n" if line.endswith("\n") else "")
        else:
            drop.add(r)
    out = []
    for i, line in enumerate(lines, 1):
        if i in repl:
            out.append(repl[i])
        elif i not in drop:
            out.append(line)
    text = re.sub(r"\n{4,}", "\n\n\n", "".join(out)).rstrip("\n") + "\n"
    return text, tree, removed


def expected_tree(tree, removed):
    for owner, how, first in removed:
        if how == "first_line":
            owner.body[0].value.value = first
        else:
            owner.body.pop(0)
            if not owner.body:
                owner.body.append(ast.Pass())
    return tree


def strip_yaml(text):
    out = []
    for line in text.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            continue
        q, cut = None, None
        for i, ch in enumerate(line):
            if q:
                if ch == q:
                    q = None
            elif ch in "'\"":
                q = ch
            elif ch == "#" and i > 0 and line[i - 1] in " \t":
                cut = i
                break
        out.append(line[:cut].rstrip() + "\n" if cut is not None else line)
    return re.sub(r"\n{3,}", "\n\n", "".join(out))


def main():
    bad, n_py, n_yaml = [], 0, 0
    for root in map(Path, sys.argv[1:]):
        for p in sorted(root.rglob("*.py")):
            src = p.read_text()
            try:
                new, tree, removed = strip_py(src)
                ok = ast.dump(ast.parse(new)) == ast.dump(expected_tree(tree, removed))
            except Exception as e:  # noqa: BLE001
                bad.append(f"{p}: {e}")
                continue
            if not ok:
                bad.append(f"{p}: syntax tree differs")
                continue
            p.write_text(new)
            n_py += 1
        for p in sorted(list(root.rglob("*.yaml")) + list(root.rglob("*.yml"))):
            text = p.read_text()
            new = strip_yaml(text)
            if yaml.safe_load(new) != yaml.safe_load(text):
                bad.append(f"{p}: yaml data differs")
                continue
            p.write_text(new)
            n_yaml += 1
    print(f"python files stripped and verified: {n_py}; yaml files: {n_yaml}; problems: {len(bad)}")
    for b in bad[:20]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
