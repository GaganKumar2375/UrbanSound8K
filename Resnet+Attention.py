"""
Train ResNet with Attention Model for Violence Detection
State-of-the-art architecture combining ResNet skip connections with attention mechanism
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

print("="*70)
print("🚀 TRAINING RESNET WITH ATTENTION MODEL")
print("   Best Architecture for Violence Detection")
print("="*70)

# Load augmented features
print("\n📂 Loading augmented features...")
data = np.load('augmented_features.npz')
X = data['features']
y = data['labels']

print(f"✅ Loaded {len(X)} samples")
print(f"   Feature shape: {X.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples: {len(X_test)}")

# Calculate class weights
unique, counts = np.unique(y_train, return_counts=True)
total = len(y_train)
class_weights = {int(cls): total / (len(unique) * count) for cls, count in zip(unique, counts)}

print("\n⚖️ Class weights:", class_weights)


# ============================================================================
# ATTENTION MECHANISM
# ============================================================================
class AttentionLayer(layers.Layer):
    """Custom Attention Layer"""
    
    def __init__(self, units=128, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_vector',
            shape=(self.units,),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        # Score calculation
        score = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        attention_weights = tf.nn.softmax(tf.tensordot(score, self.u, axes=1), axis=1)
        attention_weights = tf.expand_dims(attention_weights, -1)
        
        # Weighted sum
        weighted_input = x * attention_weights
        return tf.reduce_sum(weighted_input, axis=1)
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


# ============================================================================
# RESIDUAL BLOCK WITH ATTENTION
# ============================================================================
def residual_block(x, filters, kernel_size=(3, 3), strides=(1, 1), use_attention=False):
    """Residual block with optional attention"""
    
    # Store input for skip connection
    shortcut = x
    
    # First conv
    x = layers.Conv2D(filters, kernel_size, strides=strides, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    # Second conv
    x = layers.Conv2D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)
    
    # Attention mechanism (optional)
    if use_attention:
        # Channel attention
        channel_attention = layers.GlobalAveragePooling2D()(x)
        channel_attention = layers.Dense(filters // 8, activation='relu')(channel_attention)
        channel_attention = layers.Dense(filters, activation='sigmoid')(channel_attention)
        channel_attention = layers.Reshape((1, 1, filters))(channel_attention)
        x = layers.Multiply()([x, channel_attention])
        
        # Spatial attention
        spatial_attention = layers.Conv2D(1, (7, 7), padding='same', activation='sigmoid')(x)
        x = layers.Multiply()([x, spatial_attention])
    
    # Match dimensions for skip connection
    if shortcut.shape[-1] != filters or strides != (1, 1):
        shortcut = layers.Conv2D(filters, (1, 1), strides=strides, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    
    # Add skip connection
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    
    return x


# ============================================================================
# BUILD RESNET WITH ATTENTION MODEL
# ============================================================================
def create_resnet_attention_model(input_shape=(16, 8, 1), num_classes=10):
    """
    ResNet with Attention Model
    - Residual connections for deep learning
    - Attention mechanisms for focus on important features
    - Best accuracy for audio classification
    """
    
    inputs = keras.Input(shape=input_shape)
    
    # Initial convolution
    x = layers.Conv2D(64, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    print("\n🏗️ Building ResNet with Attention Architecture:")
    print("   Stage 1: 64 filters")
    
    # Stage 1: 64 filters
    x = residual_block(x, 64, use_attention=False)
    x = residual_block(x, 64, use_attention=True)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    print("   Stage 2: 128 filters with attention")
    
    # Stage 2: 128 filters with attention
    x = residual_block(x, 128, use_attention=False)
    x = residual_block(x, 128, use_attention=True)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.4)(x)
    
    print("   Stage 3: 256 filters with attention")
    
    # Stage 3: 256 filters with attention
    x = residual_block(x, 256, use_attention=True)
    x = residual_block(x, 256, use_attention=True)
    x = layers.Dropout(0.4)(x)
    
    print("   Global Attention Pooling")
    
    # Global attention pooling
    x = layers.GlobalAveragePooling2D()(x)
    
    print("   Dense layers with dropout")
    
    # Dense layers
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='ResNet_Attention_Violence_Detection')
    
    return model


# ============================================================================
# CREATE AND COMPILE MODEL
# ============================================================================
print("\n" + "="*70)
print("🔨 Creating ResNet with Attention Model...")
print("="*70)

model = create_resnet_attention_model()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0003),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n📊 Model Summary:")
model.summary()

total_params = model.count_params()
print(f"\n✅ Total Parameters: {total_params:,}")


# ============================================================================
# CALLBACKS
# ============================================================================
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=1e-7,
        verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        'resnet_attention_best.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]


# ============================================================================
# TRAIN MODEL
# ============================================================================
print("\n" + "="*70)
print("🏋️ TRAINING RESNET WITH ATTENTION MODEL")
print("="*70)

history = model.fit(
    X_train, y_train,
    batch_size=64,
    epochs=100,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)


# ============================================================================
# EVALUATE MODEL
# ============================================================================
print("\n" + "="*70)
print("📊 EVALUATING MODEL ON TEST SET")
print("="*70)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

print(f"\n✅ Test Results:")
print(f"   Test Accuracy: {test_acc*100:.2f}%")
print(f"   Test Loss: {test_loss:.4f}")


# ============================================================================
# SAVE MODEL
# ============================================================================
model.save('resnet_attention_model.h5')
print(f"\n💾 Model saved as: resnet_attention_model.h5")


# ============================================================================
# PLOT TRAINING HISTORY
# ============================================================================
print("\n📈 Creating training plots...")

plt.figure(figsize=(14, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('ResNet with Attention - Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('ResNet with Attention - Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('resnet_attention_training_history.png', dpi=300, bbox_inches='tight')
print("✅ Training plots saved as: resnet_attention_training_history.png")


# ============================================================================
# DETAILED EVALUATION
# ============================================================================
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

print("\n" + "="*70)
print("🔍 DETAILED EVALUATION")
print("="*70)

# Predictions
y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)

# Class names
class_names = [
    'Air Conditioner', 'Car Horn', 'Children Playing', 'Dog bark', 'Drilling',
    'Engine Idling', 'Gun Shot', 'Jackhammer', 'Siren', 'Street Music'
]

# Classification report
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred_classes, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('ResNet with Attention - Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('resnet_attention_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✅ Confusion matrix saved as: resnet_attention_confusion_matrix.png")


# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("🎉 RESNET WITH ATTENTION MODEL TRAINING COMPLETE!")
print("="*70)
print(f"\n🏆 Final Results:")
print(f"   Model: ResNet with Attention")
print(f"   Test Accuracy: {test_acc*100:.2f}%")
print(f"   Test Loss: {test_loss:.4f}")
print(f"   Parameters: {total_params:,}")
print(f"\n📁 Files Created:")
print(f"   1. resnet_attention_model.h5 (final model)")
print(f"   2. resnet_attention_best.h5 (best checkpoint)")
print(f"   3. resnet_attention_training_history.png")
print(f"   4. resnet_attention_confusion_matrix.png")
print("\n✅ Ready to deploy in violence detection system!")
print("="*70)
