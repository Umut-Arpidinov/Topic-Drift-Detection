"""Verify uploaded Qwen/Llama records and regenerate pilot comparison artifacts."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results'
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result
labels = {x['doc_id']: x for x in map(json.loads, (ROOT / 'data/manifest.jsonl').read_text().splitlines())}

def evaluate(name, setup_name, log_name):
    setup = read(OUT / setup_name)
    config = setup['definition']
    assert digest(config) == setup['experiment_hash']
    chunks = {}
    for doc_id, expected in config['document_sha256'].items():
        text = (ROOT / 'data/docs' / f'{doc_id}.txt').read_text(encoding='utf-8')
        assert hashlib.sha256(text.encode()).hexdigest() == expected, doc_id
        words = text.split()
        size = config['chunk_size']
        chunks[doc_id] = [' '.join(words[i:i+size]) for i in range(0, len(words)-size+1, size)]
    assert set(chunks) == set(labels)
    expected_keys = {(d, i) for d, c in chunks.items() for i in range(config['reference_chunks'], len(c))}
    completed = {}
    statuses = Counter()
    records = [(r, True) for r in setup.get('judgments', [])]
    records += [(json.loads(line), False) for line in (OUT / log_name).read_text(encoding='utf-8').splitlines() if line.strip()]
    for record, initial in records:
        key = (record['doc_id'], record['chunk_index'])
        assert key in expected_keys
        if not initial:
            assert record['experiment_hash'] == setup['experiment_hash']
        d, i = key
        request = {'model': config['model'], 'messages': [
            {'role': 'system', 'content': config['system_prompt']},
            {'role': 'user', 'content': json.dumps({'document_opening': '\n\n'.join(chunks[d][:config['reference_chunks']]), 'current_chunk': chunks[d][i]}, ensure_ascii=False)}
        ], **config['generation_settings']}
        assert digest(request) == record['request_sha256'], key
        statuses[record['status']] += 1
        if record['status'] != 'valid':
            continue
        response = record['full_response']
        assert response['done'] and response['done_reason'] == 'stop'
        assert not (response['message'].get('thinking') or '').strip()
        judgment = json.loads(response['message']['content'], object_pairs_hook=unique)
        assert set(judgment) == {'consistent', 'drift_type', 'confidence'}
        assert type(judgment['consistent']) is bool
        assert judgment['drift_type'] in ['none', 'topic', 'entity', 'stance']
        assert judgment['consistent'] == (judgment['drift_type'] == 'none')
        assert type(judgment['confidence']) in (float, int) and math.isfinite(judgment['confidence']) and 0 <= judgment['confidence'] <= 1
        assert judgment == record['judgment'] and key not in completed
        completed[key] = record
    assert set(completed) == expected_keys, f'{name}: missing {len(expected_keys-set(completed))}'
    rows = []
    for doc_id in sorted(chunks):
        label = labels[doc_id]
        flagged = [i for i in range(config['reference_chunks'], len(chunks[doc_id])) if not completed[doc_id, i]['judgment']['consistent']]
        guess = flagged[0] if flagged else None
        gold = label['onset']['chunk'] if label['drift'] else None
        outcome = ('clean_correct' if guess is None else 'clean_false_alarm') if gold is None else ('no_alarm' if guess is None else ('localized' if abs(guess-gold) <= 1 else 'wrong_location'))
        rows.append(dict(doc_id=doc_id, drift_type=label['drift_type'], length_class=label['length_class'], gold=gold, guess=guess, outcome=outcome, flagged_chunks=flagged))
    counts = Counter(r['outcome'] for r in rows)
    tp = counts['localized'] + counts['wrong_location']; fp = counts['clean_false_alarm']; fn = counts['no_alarm']
    metrics = dict(document_precision=tp/(tp+fp), document_recall=tp/(tp+fn), document_f1=2*tp/(2*tp+fp+fn), drift_localization_rate=counts['localized']/24, clean_false_alarm_rate=fp/6, overall_success_rate=(counts['localized']+counts['clean_correct'])/30)
    result = dict(model=config['model'], experiment_hash=setup['experiment_hash'], source_files=[setup_name, log_name], verified_judgments=len(completed), record_statuses=dict(statuses), tolerance_chunks=1, counts=dict(counts), metrics=metrics, documents=rows, flagged_judgments=sum(not r['judgment']['consistent'] for r in completed.values()))
    (OUT / 'models' / name / f'{name}_evaluation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(name, json.dumps({k:v for k,v in result.items() if k not in ['documents','source_files']}))
    return result

qwen = evaluate('qwen', 'models/qwen/configuration.json', 'models/qwen/qwen_judgments.jsonl')
llama = evaluate('llama', 'models/llama/llama_setup_20261105T185856Z_e75bc745.json', 'models/llama/llama_setup_20261105T185856Z_e75bc745_judgments.jsonl')
gemma = read(OUT / 'models/gemma/gemma_schema_evaluation_20261104T151625Z_932b680c.json')
uploaded_phi = read(OUT / 'models/phi/phi_evaluation.json')
phi = evaluate('phi', 'models/phi/phi_setup_20261105T203247Z_042bc8ee.json', 'models/phi/phi_setup_20261105T203247Z_042bc8ee_judgments.jsonl')
assert uploaded_phi['metrics'] == phi['metrics']
assert [(r['doc_id'],r['guess'],r['outcome']) for r in uploaded_phi['documents']] == [(r['doc_id'],r['guess'],r['outcome']) for r in phi['documents']]
uploaded_mistral = read(OUT / 'models/mistral/mistral_evaluation.json')
mistral = evaluate('mistral', 'models/mistral/mistral_setup_20261105T205901Z_9e098954.json', 'models/mistral/mistral_setup_20261105T205901Z_9e098954_judgments.jsonl')
assert uploaded_mistral['metrics'] == mistral['metrics']
assert [(r['doc_id'],r['guess'],r['outcome']) for r in uploaded_mistral['documents']] == [(r['doc_id'],r['guess'],r['outcome']) for r in mistral['documents']]
uploaded_nemotron = read(OUT / 'models/nemotron/nemotron_kaggle_evaluation.json')
nemotron = evaluate('nemotron', 'models/nemotron/nemotron_setup_20261105T232441Z_39e03cd4.json', 'models/nemotron/nemotron_setup_20261105T232441Z_39e03cd4_judgments.jsonl')
assert uploaded_nemotron['metrics'] == nemotron['metrics']
assert [(r['doc_id'],r['guess'],r['outcome']) for r in uploaded_nemotron['documents']] == [(r['doc_id'],r['guess'],r['outcome']) for r in nemotron['documents']]
models = {'Gemma': gemma, 'Qwen3:8B': qwen, 'Llama3.1:8B': llama, 'Phi-4 Mini': phi, 'Mistral 7B': mistral, 'Nemotron 3 Nano 4B': nemotron}
lines = ['# Full-pilot LLM comparison', '', 'Updated 6 November 2026. Same 30 documents; first inconsistent chunk; zero-based indices; localization tolerance ±1 chunk.', '', '| Model | Localized /24 | Wrong location | No alarm /24 | Clean false alarms /6 | Document F1 | Overall success |', '|---|---:|---:|---:|---:|---:|---:|']
for name, result in models.items():
    c, m = result['counts'], result['metrics']
    lines.append(f"| {name} | {c.get('localized',0)} | {c.get('wrong_location',0)} | {c.get('no_alarm',0)} | {c.get('clean_false_alarm',0)} | {m['document_f1']:.1%} | {m['overall_success_rate']:.1%} |")
lines += ['', 'Document F1 counts an alarm anywhere in a drift document as detection. Overall success counts localized drift documents plus correctly accepted clean documents.', '', '## Localization by gold drift type', '', '| Type | Gemma /6 | Qwen /6 | Llama /6 | Phi /6 | Mistral /6 | Nemotron /6 |', '|---|---:|---:|---:|---:|---:|---:|']
for kind in ['abrupt','gradual','entity','stance']:
    values = [sum(r['drift_type']==kind and r['outcome']=='localized' for r in x['documents']) for x in models.values()]
    lines.append('| '+kind+' | '+' | '.join(map(str,values))+' |')
lines += ['', '## Per-document comparison', '', '| Document | Type | Gold | Gemma | Qwen | Llama | Phi | Mistral | Nemotron | Gemma outcome | Qwen outcome | Llama outcome | Phi outcome | Mistral outcome | Nemotron outcome |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|']
csv_rows=[]
for g,q,l,p,m,n in zip(gemma['documents'], qwen['documents'], llama['documents'], phi['documents'], mistral['documents'], nemotron['documents']):
    assert g['doc_id']==q['doc_id']==l['doc_id']==p['doc_id']==m['doc_id']==n['doc_id']
    values=[q['doc_id'],q['drift_type'],q['gold'],g['guess'],q['guess'],l['guess'],p['guess'],m['guess'],n['guess'],g['outcome'],q['outcome'],l['outcome'],p['outcome'],m['outcome'],n['outcome']]
    lines.append('| '+' | '.join('—' if v is None else str(v) for v in values)+' |')
    csv_rows.append(values)
lines += ['', '## Verification and limitations', '', '- Qwen and Llama: all 913 eligible judgments verified against local document hashes, reconstructed request hashes, configuration fingerprints, strict response fields, and normal completion; duplicate/missing judgments rejected.', '- Llama combines its two setup judgments with its JSONL log. Qwen uses configuration.json and qwen_judgments.jsonl. Gemma values are carried forward from its saved full-pilot evaluation.', '- All use the same opening-reference prompt. Qwen, Llama, Phi, Mistral, and Nemotron 3 Nano 4B use Ollama Q4_K_M with JSON schema output; Gemma uses llama.cpp Q8_0. These are configuration comparisons, not controlled estimates of architecture alone.', '- Gemini remains partial and is excluded from this full-pilot table. DeepSeek has no recovered full evaluation.', '- This small, inspected pilot is exploratory. Localization by gold drift type does not measure predicted type accuracy.', f"- Inconsistent chunk judgments: Qwen {qwen['flagged_judgments']}/913; Llama {llama['flagged_judgments']}/913."]
lines += ['', '- Phi: all 913 judgments independently verified using the same checks; the recomputed predictions and metrics match the uploaded evaluation. Its two setup responses are included once. Synthetic diagnostics and the extra setup checkpoint are excluded.', f"- Phi flags {phi['flagged_judgments']}/913 chunks. All 20 wrong-location alarms precede the gold onset. Its six synthetic diagnostic requests passed but do not measure benchmark accuracy."]
lines += ['', f"- Mistral: all 913 judgments independently verified; {mistral['flagged_judgments']}/913 chunks flagged. Recomputed metrics and predictions match the uploaded evaluation. All 17 wrong-location alarms are early."]
nemotron_early = sum(r['outcome']=='wrong_location' and r['guess'] < r['gold'] for r in nemotron['documents'])
nemotron_late = sum(r['outcome']=='wrong_location' and r['guess'] > r['gold'] for r in nemotron['documents'])
lines += ['', f"- Nemotron 3 Nano 4B: all 913 judgments independently verified; {nemotron['flagged_judgments']}/913 chunks flagged. Recomputed metrics and predictions match the uploaded Kaggle evaluation. Ollama Q4_K_M, thinking disabled, JSON schema. {nemotron_early} of {nemotron_early + nemotron_late} wrong-location alarms precede the gold onset; doc_0008 is two chunks late. The incomplete OpenRouter Nemotron 3 Ultra run is a separate experiment and is excluded."]
(OUT/'comparisons/llm_full_pilot_comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with (OUT/'comparisons/llm_full_pilot_document_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.writer(f); writer.writerow(['doc_id','drift_type','gold','gemma_guess','qwen_guess','llama_guess','phi_guess','mistral_guess','nemotron_guess','gemma_outcome','qwen_outcome','llama_outcome','phi_outcome','mistral_outcome','nemotron_outcome']); writer.writerows(csv_rows)

# Gemini is partial: compare only documents with every eligible judgment.
gs = read(OUT/'models/gemini/gemini_setup_20261103T183046Z_772735a0.json')
gr = gs['judgments'] + [json.loads(l) for l in (OUT/'models/gemini/gemini_setup_20261103T183046Z_772735a0_judgments.jsonl').read_text().splitlines() if l.strip()]
gc = {}; recovered = 0
for r in gr:
    if r.get('status') == 'api_error':
        continue
    raw = r['raw_response'].strip()
    fenced = raw.startswith('```json\n') and raw.endswith('\n```')
    if fenced:
        raw = raw[len('```json\n'):-len('\n```')]
    j = json.loads(raw, object_pairs_hook=unique)
    assert set(j)=={'consistent','drift_type','confidence'}
    assert type(j['consistent']) is bool and j['drift_type'] in ['none','topic','entity','stance']
    assert j['consistent']==(j['drift_type']=='none')
    assert type(j['confidence']) in (int,float) and math.isfinite(j['confidence']) and 0<=j['confidence']<=1
    if not fenced:
        assert j == r['judgment']
    key=(r['doc_id'],r['chunk_index']); assert key not in gc
    gc[key]=j; recovered += int(fenced)
shared = [d for d,l in sorted(labels.items()) if all((d,i) in gc for i in range(3,l['n_chunks']))]
gemini_rows=[]
for d in shared:
    l=labels[d]; flags=[i for i in range(3,l['n_chunks']) if not gc[d,i]['consistent']]
    guess=flags[0] if flags else None; gold=l['onset']['chunk'] if l['drift'] else None
    outcome=('clean_correct' if guess is None else 'clean_false_alarm') if gold is None else ('no_alarm' if guess is None else ('localized' if abs(guess-gold)<=1 else 'wrong_location'))
    gemini_rows.append(dict(doc_id=d,drift_type=l['drift_type'],gold=gold,guess=guess,outcome=outcome))
matched={'Gemini 3.5 Flash-Lite':gemini_rows, **{n:[r for r in v['documents'] if r['doc_id'] in shared] for n,v in models.items()}}
nd=sum(labels[d]['drift'] for d in shared); nc=len(shared)-nd
mt=['## Matched comparison including Gemini','',f'Only the {len(shared)} documents completed by all four models: doc_0001–doc_0016 and doc_0025. There are {nd} drift documents and {nc} clean document. Partial doc_0017 is excluded.','', '| Model | Localized | Wrong location | No alarm | Clean false alarms | Overall success |','|---|---:|---:|---:|---:|---:|']
for n,rs in matched.items():
    c=Counter(r['outcome'] for r in rs)
    mt.append(f"| {n} | {c['localized']}/{nd} ({c['localized']/nd:.1%}) | {c['wrong_location']} | {c['no_alarm']} | {c['clean_false_alarm']}/{nc} | {(c['localized']+c['clean_correct'])/len(shared):.1%} |")
mt += ['',f'Gemini has {len(gc)} usable judgments, including {recovered} recovered by removing exact outer Markdown fences. Raw responses remain unchanged; recovery is not strict-format success. Gemini uses prompt-only JSON instructions; the other three models enforce schemas. No stance documents and only one clean document are represented, so this subset cannot establish full-pilot superiority.','', '### Matched per-document predictions','', '| Document | Gold | Gemini | Gemma | Qwen | Llama |','|---|---:|---:|---:|---:|---:|']
matched_csv=[]
for d in shared:
    row=[d, labels[d]['onset']['chunk'] if labels[d]['drift'] else None]+[next(r['guess'] for r in rs if r['doc_id']==d) for rs in matched.values()]
    mt.append('| '+' | '.join('—' if x is None else str(x) for x in row)+' |'); matched_csv.append(row)
mt = [s.replace('all four models', 'all seven models').replace('other three models', 'other six models').replace('| Gemini | Gemma | Qwen | Llama |', '| Gemini | Gemma | Qwen | Llama | Phi | Mistral | Nemotron |') for s in mt]
mt[mt.index('| Document | Gold | Gemini | Gemma | Qwen | Llama | Phi | Mistral | Nemotron |')+1] = '|---|---:|---:|---:|---:|---:|---:|---:|---:|'
(OUT/'comparisons/llm_matched_subset_comparison.md').write_text('# Seven-model comparison\n\n'+'\n'.join(mt)+'\n',encoding='utf-8')
with (OUT/'comparisons/llm_full_pilot_comparison.md').open('a',encoding='utf-8') as f:
    f.write('\n'+'\n'.join(mt)+'\n')
with (OUT/'comparisons/llm_matched_document_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f); w.writerow(['doc_id','gold','gemini_guess','gemma_guess','qwen_guess','llama_guess','phi_guess','mistral_guess','nemotron_guess']); w.writerows(matched_csv)
(OUT/'models/gemini/gemini_partial_evaluation.json').write_text(json.dumps(dict(usable_judgments=len(gc),recovered_format=recovered,complete_documents=len(shared),documents=gemini_rows),indent=2),encoding='utf-8')
print('\n'.join(mt[:11]))
