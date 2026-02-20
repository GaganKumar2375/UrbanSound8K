"""
Extract and augment features from UrbanSound8K dataset
Creates augmented_features.npz for training
"""

import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm
import os

print("="*70)
print("🎵 EXTRACTING FEATURES FROM URBANSOUND8K DATASET")
print("="*70)

# Load metadata
print("\n📂 Loading metadata...")
metadata = pd.read_csv('UrbanSound8K.csv')
print(f"✅ Found {len(metadata)} audio files")

# Class mapping
class_names = sorted(metadata['class'].unique())
class_to_id = {name: idx for idx, name in enumerate(class_names)}
print(f"\n📊 Classes: {len(class_names)}")
for name, idx in class_to_id.items():
    count = len(metadata[metadata['class'] == name])
    print(f"   {idx}. {name}: {count} samples")


def extract_features(audio_path):
    """Extract mel spectrogram features"""
    try:
        # Load audio
        audio, sr = librosa.load(audio_path, duration=4.0, sr=22050)
        
        # Extract mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Take mean across time
        features = np.mean(mel_spec_db, axis=1)
        
        # Reshape to (16, 8, 1)
        return features.reshape(16, 8, 1)
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None


def augment_audio(audio_path):
    """Create augmented versions of audio"""
    try:
        audio, sr = librosa.load(audio_path, duration=4.0, sr=22050)
        augmented_audios = [audio]  # Original
        
        # Augmentation 1: Add white noise
        noise = np.random.normal(0, 0.005, audio.shape)
        augmented_audios.append(audio + noise)
        
        # Augmentation 2: Time stretch
        stretched = librosa.effects.time_stretch(audio, rate=1.1)
        # Ensure same length
        if len(stretched) > len(audio):
            stretched = stretched[:len(audio)]
        else:
            stretched = np.pad(stretched, (0, len(audio) - len(stretched)))
        augmented_audios.append(stretched)
        
        # Augmentation 3: Pitch shift
        pitched = librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)
        augmented_audios.append(pitched)
        
        return augmented_audios
    except Exception as e:
        print(f"Error augmenting {audio_path}: {e}")
        return None


# Extract features
print("\n🔧 Extracting features with augmentation...")
print("   This will take several minutes...")

features_list = []
labels_list = []

for idx, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Processing"):
    fold = f"fold{row['fold']}"
    filename = row['slice_file_name']
    filepath = os.path.join(fold, filename)
    
    if not os.path.exists(filepath):
        continue
    
    # Get label
    label = class_to_id[row['class']]
    
    # Get augmented audio versions
    augmented_audios = augment_audio(filepath)
    
    if augmented_audios is None:
        continue
    
    # Extract features from each augmented version
    for aug_audio in augmented_audios:
        # Process augmented audio
        mel_spec = librosa.feature.melspectrogram(y=aug_audio, sr=22050, n_mels=128)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        feature = np.mean(mel_spec_db, axis=1).reshape(16, 8, 1)
        
        features_list.append(feature)
        labels_list.append(label)

# Convert to numpy arrays
features = np.array(features_list)
labels = np.array(labels_list)

print(f"\n✅ Feature extraction complete!")
print(f"   Total samples: {len(features)} (with 4x augmentation)")
print(f"   Feature shape: {features.shape}")
print(f"   Labels shape: {labels.shape}")

# Save features
print("\n💾 Saving features...")
np.savez('augmented_features.npz', features=features, labels=labels)
print("✅ Saved as: augmented_features.npz")

# Show class distribution
print("\n📊 Augmented dataset distribution:")
unique, counts = np.unique(labels, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"   {class_names[cls]}: {count} samples")

print("\n" + "="*70)
print("🎉 FEATURE EXTRACTION COMPLETE!")
print("="*70)
print("\n💡 Next: Run train_resnet_attention.py to train the model")
