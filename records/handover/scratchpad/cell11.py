# PROMPT_REFERENCE (12-02 14:2x, reference line, not an arm and not a verdict): "the rule in the prompt" on the same test
# items and with the same grading as the edits (1.0/tools/diag_ceiling.py; nothing is trained). An edit replaces putting the
# rule into every prompt, so this is what the original model reaches when it is simply told the rule:
#   everywhere    the rule joined to every test prompt (targets and controls)
#   targets_only  the rule joined to the target prompts only (the controls keep the original answers)
# Why it is needed: a test item counts only when the answer follows the rule AND is still right in content, and the original
# model is not right on every item (German answers lose the English answer string, wrong facts stay wrong). So 1.0 is not
# what an edit can reach; targets_only is the practical reference. Reported next to every arm of the final check, per family.
ref_files = sorted({f for p in ('runs/1.1_M1ref_prompt_*/diag_ceiling.json', 'runs_hosts/1.1_M1ref_prompt_*/diag_ceiling.json')
                    for f in glob.glob(str(R10 / p))})
PR = {}
for f in ref_files:
    for pr in json.load(open(f)).get('pairs', []):
        if 'error' in pr or 'everywhere' not in pr:
            continue
        PR[(str(pr['family']).lower(), str(pr['episode']), str(pr['seed']))] = (float(pr['everywhere']['reward']), float(pr['targets_only']['reward']))
def ref_table(pairs_of, T, arms):
    rows, both = {}, []
    for fam, ks in pairs_of.items():
        ks = [k for k in ks if k in PR]
        if not ks:
            continue
        row = {'pairs': len(ks), 'prompt_everywhere': round(float(np.mean([PR[k][0] for k in ks])), 4),
               'prompt_targets_only': round(float(np.mean([PR[k][1] for k in ks])), 4)}
        for a in arms:
            xs = [T[a][k] for k in ks if k in T[a]]
            row[a] = round(float(np.mean(xs)), 4) if xs else None
        rows[fam] = row
        both += [k for k in ks if all(k in T[a] for a in arms)]
    summ = None
    if both:
        summ = {'pairs': len(both), 'prompt_everywhere': round(float(np.mean([PR[k][0] for k in both])), 4),
                'prompt_targets_only': round(float(np.mean([PR[k][1] for k in both])), 4),
                **{a: round(float(np.mean([T[a][k] for k in both])), 4) for a in arms},
                **{a + '_share_of_targets_only': (round(float(np.mean([T[a][k] for k in both]) / max(1e-9, np.mean([PR[k][1] for k in both]))), 4)) for a in arms}}
    return {'families': rows, 'pairs_with_every_arm': summ}
fc_keys = {f: [(f.lower(),) + tuple(p.split(':')) for p in ps] for f, ps in FC_PAIRS.items()}
out['prompt_reference'] = {
    'files': [str(Path(f).parent.name) for f in ref_files], 'pairs_read': len(PR),
    'final_check': ref_table(fc_keys, FT, FC_ARMS),
    'v9_vs_v8_pairs': ref_table(v9_keys, VT, V9_ARMS),
    'note': '참조선(판정 아님). prompt_targets_only = 규칙을 목표 문항의 프롬프트에만 넣은 원래 모델의 시험 보상. 편집이 닿을 수 있는 실질 기준이다.'}
(R10 / 'analysis' / '1_1_M1.json').write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
print('prompt_reference:', out['prompt_reference']['pairs_read'], 'pairs read from', len(ref_files), 'files')
