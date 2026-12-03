"""Seal the final protocol BEFORE generating any final-test pose predictions."""
from pathlib import Path
import json,hashlib,datetime
from confirm import CONFIGS
ROOT=Path(__file__).resolve().parents[3];BASELINES=ROOT/'experiments/baselines'
path=BASELINES/'locked_method.json'
if path.exists():raise SystemExit('Method already locked; do not change it after test access.')
record={'locked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'primary':'complete','configs':CONFIGS,
 'selection_reason':'On 32 validation clips, five-frame mean had lowest NME and angular error and best continuity among tested temporal baselines. Add fixed flexion projection for structural validity. No new filtering algorithm is claimed.',
 'target_setting':'Fully automatic single-person full-frame MediaPipe; assisted crop/association trials were worse and excluded from primary method. Their development results will be disclosed.',
 'primary_tests':['NME complete minus raw','PCK05 complete minus raw','angle MAE complete minus raw','rig angular second differences complete minus raw'],
 'additional_comparisons':['all fixed lag baselines at equal2frame buffering','zero-buffer baselines reported separately','constraint removal via mean5','one-frame gaussian buffering'],
 'latency':'2 input frames of deliberate buffering;66.7ms only under assumed30Hz, plus measured computation. No zero-latency claim.',
 'failure_policy':'Keep all96 frozen test clips. Conditional NME alongside PCK with missing-frame penalties and coverage. Do not tune or drop clips after test access.',
 'statistics':'5000 paired sequence bootstrap resamples,seed20261202; mean and per-action values; no independent-frame inference.',
 'split_sha256':hashlib.sha256((BASELINES/'splits.json').read_bytes()).hexdigest(),
 'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASELINES/'src/confirm.py',BASELINES/'src/infer_target.py',BASELINES/'src/lag_sweep.py',ROOT/'src/motion.py']}}
path.write_text(json.dumps(record,indent=2));print('Locked final protocol',path)
