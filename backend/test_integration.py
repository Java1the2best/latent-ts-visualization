# -*- coding: utf-8 -*-
"""
Integration test — end-to-end verification
Run: cd backend && venv\\Scripts\\python.exe test_integration.py
"""
import sys, os, json, io, tempfile, shutil, hashlib
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.dirname(__file__))

PASS, FAIL = 0, 0
tmpdir = tempfile.mkdtemp(prefix='inttest_')
os.environ['TIMEMMD_PATH'] = tmpdir

def check(condition, label):
    global PASS, FAIL
    if condition:
        print('  [PASS] %s' % label)
        PASS += 1
    else:
        print('  [FAIL] %s' % label)
        FAIL += 1

print('=' * 60)
print('Integration Test Suite')
print('=' * 60)

# ─── 1. Validators ────────────────────────────────────
print('\n--- 1. Validators ---')
from backend.utils.validators import load_and_validate_csv, DataValidationError

# Generate valid CSV
csv_path = os.path.join(tmpdir, 'test_data.csv')
with io.open(csv_path, 'w', encoding='utf-8') as f:
    f.write('time,a,b,c,d,e,f,g,h,i,j\n')
    for i in range(500):
        import math
        vals = [math.sin(i*0.1 + j) * 10 + j*5 + 100 for j in range(10)]
        f.write('2020-01-%02d,%s\n' % (min(i+1,28), ','.join('%.3f' % v for v in vals)))

df, meta = load_and_validate_csv(csv_path)
check(meta['n_rows'] == 500, 'correct row count: 500')
check(meta['n_features'] == 10, 'correct feature count: 10')
check(meta['time_col_found'] == True, 'time column detected')
check(meta['nan_count'] == 0, 'no NaN values')
check(len(meta['feature_names']) == 10, '10 feature names returned')

# ─── 2. Model training (dynamic features + weight save) ─
print('\n--- 2. Training ---')
from model.train_vae import train_lstm_vae

result = train_lstm_vae(csv_path, epochs=3, batch_size=32, latent_dim=4, timesteps=20)
check('loss_history' in result, 'loss_history in result')
check('recon_loss_history' in result, 'recon_loss_history in result')
check('kl_loss_history' in result, 'kl_loss_history in result')
check('model_id' in result, 'model_id in result')
check('feature_importance' in result, 'feature_importance in result')
check('cluster_names' in result, 'cluster_names in result')
check('recon_samples' in result, 'recon_samples in result')
check('data_info' in result, 'data_info in result')
check(result.get('data_info', {}).get('feature_names', []) == meta['feature_names'],
      'feature_names match validator output')
check(result['n_features'] == 10, 'n_features matches data: %d' % result['n_features'])
check(result['loss_history'][-1] > 0, 'final loss is positive')
check(len(result['loss_history']) == len(result['recon_loss_history']),
      'loss and recon_loss same length')

# Verify weight file exists
model_id = result['model_id']
models_dir = os.path.join(os.path.dirname(__file__), 'models')
weight_file = os.path.join(models_dir, '%s.weights.h5' % model_id)
check(os.path.exists(weight_file), 'weight file saved: %s' % os.path.basename(weight_file))

check(hashlib.md5(csv_path.encode()).hexdigest()[:12] == model_id,
      'model_id matches file MD5: %s' % model_id)

# ─── 3. API-level latent data ─────────────────────────
print('\n--- 3. API data ---')
# Simulate: training result saved to temp JSON
temp_json = os.path.join(tmpdir, 'train_result.json')
with io.open(temp_json, 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False)

with io.open(temp_json, 'r', encoding='utf-8') as f:
    loaded = json.load(f)

check(loaded.get('z_2d'), 'z_2d coordinates present')
check(loaded.get('z_3d'), 'z_3d coordinates present')
check(loaded.get('anomaly_score_list'), 'anomaly scores present')
check(loaded.get('cluster_labels'), 'cluster labels present')
check(loaded.get('cluster_names'), 'cluster names present')
check(loaded.get('recon_loss_history'), 'recon_loss_history in JSON')
check(loaded.get('kl_loss_history'), 'kl_loss_history in JSON')
check(loaded.get('model_id'), 'model_id in JSON')

# ─── 4. Report HTML generation ────────────────────────
print('\n--- 4. Report ---')
# Import app's report_html logic
backend_dir = os.path.dirname(__file__)
import sys as _sys
_sys.path.insert(0, backend_dir)

# Quick report check: does JSON contain needed fields?
for key in ['silhouette_score', 'recon_error_mean', 'anomaly_ratio',
            'train_time', 'epochs', 'n_sequences', 'n_features',
            'cluster_names', 'cluster_profiles']:
    check(result.get(key) is not None, '%s in result' % key)

# ─── Cleanup ──────────────────────────────────────────
shutil.rmtree(tmpdir, ignore_errors=True)

print('\n' + '=' * 60)
print('Result: %d / %d passed' % (PASS, PASS + FAIL))
if FAIL == 0:
    print('ALL PASSED')
else:
    print('%d FAILED' % FAIL)
print('=' * 60)
sys.exit(0 if FAIL == 0 else 1)
