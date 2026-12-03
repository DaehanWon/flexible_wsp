import json, sys

src, dst = sys.argv[1], sys.argv[2]
cells, cur, kind = [], [], None


def flush():
    if kind is None:
        return
    lines = list(cur)
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    if kind == 'markdown':
        lines = [l[2:] if l.startswith('# ') else l[1:] if l.startswith('#') else l for l in lines]
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': [l + '\n' for l in lines[:-1]] + lines[-1:]})
    else:
        cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                      'source': [l + '\n' for l in lines[:-1]] + lines[-1:]})


for line in open(src, encoding='utf-8').read().split('\n'):
    if line.startswith('# %% [markdown]'):
        flush(); cur, kind = [], 'markdown'
    elif line.startswith('# %%'):
        flush(); cur, kind = [], 'code'
    else:
        cur.append(line)
flush()
nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
json.dump(nb, open(dst, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('cells', len(cells))
