import sys
sys.path.append('../model')
from data_loader import TimeMMDDataLoader
from train_vae import train_lstm_vae
import tempfile

# Generate test data
loader = TimeMMDDataLoader()
data = loader.generate_synthetic_domain_data('Agriculture', 500, 5)

# Save to temp file
with tempfile.NamedTemporaryFile(suffix='.csv', delete=False, mode='w') as f:
    data.to_csv(f.name, index=False)
    temp_path = f.name

print('Starting training test...')
result = train_lstm_vae(temp_path, epochs=2, batch_size=16, latent_dim=4, timesteps=30)
print('Training completed!')
print('Train time:', result['train_time'], 's')
print('Anomaly count:', result['anomaly_count'])
print('Silhouette score:', result['silhouette_score'])
