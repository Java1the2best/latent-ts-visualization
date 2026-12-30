# -*- coding: utf-8 -*-
"""
Quick smoke test — verifies training pipeline runs end-to-end.
Run: python test_train.py   (from project root)
"""
import sys, os, tempfile, io

# Fix paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'model'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from data_loader import TimeMMDDataLoader
from train_vae import train_lstm_vae

PASS, FAIL = 0, 0
tmpdir = tempfile.mkdtemp(prefix='smoke_')

def check(cond, label):
    global PASS, FAIL
    if cond:
        print(f'  [PASS] {label}')
        PASS += 1
    else:
        print(f'  [FAIL] {label}')
        FAIL += 1

print('=' * 60)
print('Smoke Test — Quick Pipeline Verification')
print('=' * 60)

# Generate synthetic test data
print('\n--- Generating synthetic data ---')
loader = TimeMMDDataLoader()
df = loader._generate_realistic_domain_data('Agriculture', n_samples=500)
csv_path = os.path.join(tmpdir, 'smoke_test.csv')
df.to_csv(csv_path, index=False)
check(len(df) == 500, f'Synthetic data generated: {len(df)} rows')

# Run lightweight training
print('\n--- Running training (2 epochs) ---')
result = train_lstm_vae(csv_path, epochs=2, batch_size=32, latent_dim=4, timesteps=30)

check('loss_history' in result, 'loss_history present')
check('recon_loss_history' in result, 'recon_loss_history present')
check('kl_loss_history' in result, 'kl_loss_history present')
check('model_id' in result, 'model_id present')
check('z_2d' in result, 'z_2d coordinates present')
check('z_3d' in result, 'z_3d coordinates present')
check('anomaly_score_list' in result, 'anomaly scores present')
check('cluster_labels' in result, 'cluster labels present')
check('feature_importance' in result, 'feature importance present')
check(result['train_time'] >= 0, f'Train time: {result["train_time"]:.1f}s')
check(result['anomaly_count'] >= 0, f'Anomaly count: {result["anomaly_count"]}')
check(result['silhouette_score'] is not None, f'Silhouette: {result.get("silhouette_score", "N/A")}')

# Cleanup
import shutil
shutil.rmtree(tmpdir, ignore_errors=True)

print(f'\nResult: {PASS}/{PASS+FAIL} passed')
print('ALL PASSED' if FAIL == 0 else f'{FAIL} FAILED')
sys.exit(0 if FAIL == 0 else 1)
