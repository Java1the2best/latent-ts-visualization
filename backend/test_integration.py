# -*- coding: utf-8 -*-
#覆盖了从数据读入、训练、结果序列化、到 HTTP API 的全链路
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

# ─── 5. API Endpoint Tests (Flask test client) ───────
# NOTE: This app uses JSON body 'code' field for status, HTTP status is always 200
print('\n--- 5. API Endpoints ---')

# Set up temp upload folder for API tests
api_upload_dir = os.path.join(tmpdir, 'api_uploads')
api_temp_dir = os.path.join(tmpdir, 'api_temp')
os.makedirs(api_upload_dir, exist_ok=True)
os.makedirs(api_temp_dir, exist_ok=True)

# Import Flask app with overridden paths
from app import app as flask_app
flask_app.config['UPLOAD_FOLDER'] = api_upload_dir
flask_app.config['TEMP_FOLDER'] = api_temp_dir
flask_app.config['TESTING'] = True

# Patch module-level globals
import app as app_mod
app_mod.UPLOAD_FOLDER = api_upload_dir
app_mod.TEMP_FOLDER = api_temp_dir

client = flask_app.test_client()

# 5a. Health endpoint
r = client.get('/api/health')
d = r.get_json()
check(d['code'] == 200, '/api/health code=200')
check('data' in d, '/api/health has data field')
check('uploaded_files' in d['data'], '/api/health reports uploaded_files')

# 5b. File list
r = client.get('/api/files')
d = r.get_json()
check(d['code'] == 200, '/api/files code=200')
check(len(d['data']['files']) == 0, '/api/files empty when no uploads')

# 5c. Train without dataset → code 400
r = client.post('/api/train-model', json={})
d = r.get_json()
check(d['code'] == 400, 'empty body → code 400')

r = client.post('/api/train-model', json={'filename': '', 'epochs': 30})
d = r.get_json()
check(d['code'] == 400, 'empty filename → code 400')

r = client.post('/api/train-model', json={'filename': 'nonexistent.csv', 'epochs': 30})
d = r.get_json()
check(d['code'] == 404, 'nonexistent file → code 404')
check('文件' in d.get('msg', ''), '404 msg mentions file')

# 5d. Train with empty CSV (0 bytes) → code 400
empty_csv = os.path.join(api_upload_dir, 'empty.csv')
with io.open(empty_csv, 'w', encoding='utf-8') as f:
    f.write('')
r = client.post('/api/train-model',
                json={'filename': 'empty.csv', 'epochs': 30, 'batch_size': 32,
                      'latent_dim': 4, 'timesteps': 30})
d = r.get_json()
check(d['code'] == 400, 'empty file (0 bytes) → code 400')
check('空' in d.get('msg', ''), 'empty file msg has "空"')

# 5e. Train with header-only CSV → code 400
header_csv = os.path.join(api_upload_dir, 'header_only.csv')
with io.open(header_csv, 'w', encoding='utf-8') as f:
    f.write('a,b,c\n')
r = client.post('/api/train-model',
                json={'filename': 'header_only.csv', 'epochs': 30, 'batch_size': 32,
                      'latent_dim': 4, 'timesteps': 30})
d = r.get_json()
check(d['code'] == 400, 'header-only CSV → code 400')
check('表头' in d.get('msg', ''), 'header-only msg has "表头"')

# 5f. Train with too-few-rows CSV → code 400
few_csv = os.path.join(api_upload_dir, 'few_rows.csv')
with io.open(few_csv, 'w', encoding='utf-8') as f:
    f.write('a,b,c\n')
    for i in range(10):
        f.write(f'{i},{i*2},{i*3}\n')
r = client.post('/api/train-model',
                json={'filename': 'few_rows.csv', 'epochs': 30, 'batch_size': 32,
                      'latent_dim': 4, 'timesteps': 30})
d = r.get_json()
check(d['code'] == 400, '<100 rows → code 400')
check('行' in d.get('msg', ''), 'too few rows msg has "行"')

# 5g. Invalid training params → code 400
valid_csv = os.path.join(api_upload_dir, 'valid.csv')
with io.open(valid_csv, 'w', encoding='utf-8') as f:
    f.write('time,a,b,c,d,e\n')
    for i in range(200):
        import math as _m
        vs = ','.join(f'{_m.sin(i*0.1 + j)*5 + j*10 + 50:.3f}' for j in range(5))
        f.write(f'2020-01-{min(i+1,28):02d},{vs}\n')

r = client.post('/api/train-model',
                json={'filename': 'valid.csv', 'epochs': 9999, 'batch_size': 32,
                      'latent_dim': 4, 'timesteps': 30})
d = r.get_json()
check(d['code'] == 400, 'out-of-range epochs → code 400')
check('参数' in d.get('msg', ''), 'bad params msg has "参数"')

# 5h. Train with valid data → code 200 (minimal 5 epochs)
r = client.post('/api/train-model',
                json={'filename': 'valid.csv', 'epochs': 5, 'batch_size': 16,
                      'latent_dim': 4, 'timesteps': 20})
d = r.get_json()
check(d['code'] == 200, 'valid data → code 200')
check(d.get('msg') == '训练完成', 'valid data msg = 训练完成')
check('train_time' in d.get('data', {}), 'returns train_time')
check('anomaly_count' in d.get('data', {}), 'returns anomaly_count')
check('silhouette_score' in d.get('data', {}), 'returns silhouette_score')
check('feature_importance' in d.get('data', {}), 'returns feature_importance')
check('z_2d' in d.get('data', {}), 'returns z_2d')
check('anomaly_score_list' in d.get('data', {}), 'returns anomaly_score_list')

# 5i. HTML pages
r = client.get('/splash')
check(r.status_code == 200, '/splash returns 200')
check(b'<!DOCTYPE' in r.data, '/splash is HTML')

r = client.get('/')
check(r.status_code == 200, '/ returns 200')
check(b'<!DOCTYPE' in r.data, '/ is HTML')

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
