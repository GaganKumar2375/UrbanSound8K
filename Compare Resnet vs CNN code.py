"""
Compare CNN vs ResNet+Attention Models
Evaluate both models and show detailed comparison metrics
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

print("="*70)
print("📊 MODEL COMPARISON: CNN vs ResNet+Attention")
print("="*70)

# Load augmented features
print("\n📂 Loading test data...")
data = np.load('augmented_features.npz')
X = data['features']
y = data['labels']

# Split data (same split as training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Test samples: {len(X_test)}")

# Class names
class_names = [
    'Air Conditioner', 'Car Horn', 'Children Playing', 'Dog bark', 'Drilling',
    'Engine Idling', 'Gun Shot', 'Jackhammer', 'Siren', 'Street Music'
]

# Violence categories
VIOLENT = ['Gun Shot']
HIGH_ALERT = ['Siren', 'Children Playing']

print(f"\n🎯 Classes: {len(class_names)}")
print(f"   Violence: {VIOLENT}")
print(f"   High Alert: {HIGH_ALERT}")


# ============================================================================
# Load CNN Model
# ============================================================================
print("\n" + "="*70)
print("📥 LOADING CNN MODEL")
print("="*70)

try:
    cnn_model = keras.models.load_model('urban_sound_model_augmented.h5', compile=False)
    cnn_model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    print("✅ CNN model loaded successfully")
    cnn_available = True
except Exception as e:
    print(f"❌ CNN model not found: {e}")
    cnn_available = False


# ============================================================================
# Load ResNet+Attention Model
# ============================================================================
print("\n" + "="*70)
print("📥 LOADING RESNET+ATTENTION MODEL")
print("="*70)

try:
    resnet_model = keras.models.load_model('resnet_attention_model.h5', compile=False)
    resnet_model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    print("✅ ResNet+Attention model loaded successfully")
    resnet_available = True
except Exception as e:
    print(f"⚠️ Final model not found, trying checkpoint...")
    try:
        resnet_model = keras.models.load_model('resnet_attention_best.h5', compile=False)
        resnet_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        print("✅ ResNet+Attention checkpoint loaded successfully")
        resnet_available = True
    except Exception as e2:
        print(f"❌ ResNet+Attention model not found: {e2}")
        resnet_available = False


# ============================================================================
# Evaluate Models
# ============================================================================
results = {}

if cnn_available:
    print("\n" + "="*70)
    print("🔍 EVALUATING CNN MODEL")
    print("="*70)
    
    cnn_loss, cnn_acc = cnn_model.evaluate(X_test, y_test, verbose=0)
    cnn_predictions = cnn_model.predict(X_test, verbose=0)
    cnn_pred_classes = np.argmax(cnn_predictions, axis=1)
    
    # Calculate metrics
    cnn_precision, cnn_recall, cnn_f1, _ = precision_recall_fscore_support(
        y_test, cnn_pred_classes, average='weighted'
    )
    
    results['CNN'] = {
        'accuracy': cnn_acc,
        'loss': cnn_loss,
        'precision': cnn_precision,
        'recall': cnn_recall,
        'f1_score': cnn_f1,
        'predictions': cnn_pred_classes,
        'probabilities': cnn_predictions
    }
    
    print(f"\n✅ CNN Results:")
    print(f"   Accuracy:  {cnn_acc*100:.2f}%")
    print(f"   Loss:      {cnn_loss:.4f}")
    print(f"   Precision: {cnn_precision:.4f}")
    print(f"   Recall:    {cnn_recall:.4f}")
    print(f"   F1-Score:  {cnn_f1:.4f}")

if resnet_available:
    print("\n" + "="*70)
    print("🔍 EVALUATING RESNET+ATTENTION MODEL")
    print("="*70)
    
    resnet_loss, resnet_acc = resnet_model.evaluate(X_test, y_test, verbose=0)
    resnet_predictions = resnet_model.predict(X_test, verbose=0)
    resnet_pred_classes = np.argmax(resnet_predictions, axis=1)
    
    # Calculate metrics
    resnet_precision, resnet_recall, resnet_f1, _ = precision_recall_fscore_support(
        y_test, resnet_pred_classes, average='weighted'
    )
    
    results['ResNet+Attention'] = {
        'accuracy': resnet_acc,
        'loss': resnet_loss,
        'precision': resnet_precision,
        'recall': resnet_recall,
        'f1_score': resnet_f1,
        'predictions': resnet_pred_classes,
        'probabilities': resnet_predictions
    }
    
    print(f"\n✅ ResNet+Attention Results:")
    print(f"   Accuracy:  {resnet_acc*100:.2f}%")
    print(f"   Loss:      {resnet_loss:.4f}")
    print(f"   Precision: {resnet_precision:.4f}")
    print(f"   Recall:    {resnet_recall:.4f}")
    print(f"   F1-Score:  {resnet_f1:.4f}")


# ============================================================================
# Comparison Summary
# ============================================================================
if len(results) >= 2:
    print("\n" + "="*70)
    print("🏆 COMPARISON SUMMARY")
    print("="*70)
    
    cnn_res = results['CNN']
    resnet_res = results['ResNet+Attention']
    
    print("\n📊 Overall Metrics:")
    print(f"\n{'Metric':<15} {'CNN':<15} {'ResNet+Att':<15} {'Winner':<10}")
    print("-" * 55)
    
    metrics = [
        ('Accuracy', cnn_res['accuracy'], resnet_res['accuracy']),
        ('Precision', cnn_res['precision'], resnet_res['precision']),
        ('Recall', cnn_res['recall'], resnet_res['recall']),
        ('F1-Score', cnn_res['f1_score'], resnet_res['f1_score']),
    ]
    
    for metric_name, cnn_val, resnet_val in metrics:
        cnn_str = f"{cnn_val*100:.2f}%"
        resnet_str = f"{resnet_val*100:.2f}%"
        winner = "ResNet+Att" if resnet_val > cnn_val else ("CNN" if cnn_val > resnet_val else "Tie")
        print(f"{metric_name:<15} {cnn_str:<15} {resnet_str:<15} {winner:<10}")
    
    # Loss (lower is better)
    print(f"{'Loss':<15} {cnn_res['loss']:<15.4f} {resnet_res['loss']:<15.4f} {'ResNet+Att' if resnet_res['loss'] < cnn_res['loss'] else 'CNN':<10}")
    
    # Accuracy improvement
    acc_improvement = (resnet_res['accuracy'] - cnn_res['accuracy']) * 100
    if acc_improvement > 0:
        print(f"\n🚀 ResNet+Attention is {acc_improvement:.2f}% more accurate!")
    elif acc_improvement < 0:
        print(f"\n📊 CNN is {abs(acc_improvement):.2f}% more accurate!")
    else:
        print(f"\n🤝 Both models have equal accuracy!")


# ============================================================================
# Per-Class Accuracy
# ============================================================================
if len(results) >= 2:
    print("\n" + "="*70)
    print("📈 PER-CLASS ACCURACY COMPARISON")
    print("="*70)
    
    print(f"\n{'Class':<20} {'CNN':<12} {'ResNet+Att':<12} {'Better':<10}")
    print("-" * 54)
    
    for i, class_name in enumerate(class_names):
        class_mask = y_test == i
        if np.sum(class_mask) > 0:
            cnn_class_acc = np.mean(cnn_pred_classes[class_mask] == y_test[class_mask])
            resnet_class_acc = np.mean(resnet_pred_classes[class_mask] == y_test[class_mask])
            
            cnn_str = f"{cnn_class_acc*100:.1f}%"
            resnet_str = f"{resnet_class_acc*100:.1f}%"
            better = "ResNet+Att" if resnet_class_acc > cnn_class_acc else ("CNN" if cnn_class_acc > resnet_class_acc else "Tie")
            
            # Highlight violence class
            prefix = "🔴 " if class_name in VIOLENT else ("⚡ " if class_name in HIGH_ALERT else "   ")
            
            print(f"{prefix}{class_name:<17} {cnn_str:<12} {resnet_str:<12} {better:<10}")


# ============================================================================
# Violence Detection Performance
# ============================================================================
if len(results) >= 2:
    print("\n" + "="*70)
    print("🚨 VIOLENCE DETECTION PERFORMANCE")
    print("="*70)
    
    # Gun Shot detection
    gun_shot_idx = class_names.index('Gun Shot')
    gun_shot_mask = y_test == gun_shot_idx
    
    if np.sum(gun_shot_mask) > 0:
        cnn_gun_acc = np.mean(cnn_pred_classes[gun_shot_mask] == gun_shot_idx)
        resnet_gun_acc = np.mean(resnet_pred_classes[gun_shot_mask] == gun_shot_idx)
        
        print(f"\n🔴 Gun Shot Detection (Violence):")
        print(f"   CNN:            {cnn_gun_acc*100:.2f}%")
        print(f"   ResNet+Attention: {resnet_gun_acc*100:.2f}%")
        if resnet_gun_acc > cnn_gun_acc:
            print(f"   🏆 Winner: ResNet+Attention (+{(resnet_gun_acc-cnn_gun_acc)*100:.2f}%)")
        elif cnn_gun_acc > resnet_gun_acc:
            print(f"   🏆 Winner: CNN (+{(cnn_gun_acc-resnet_gun_acc)*100:.2f}%)")
        else:
            print(f"   🤝 Tie!")


# ============================================================================
# Save Comparison Report
# ============================================================================
print("\n" + "="*70)
print("💾 SAVING COMPARISON REPORT")
print("="*70)

with open('model_comparison_report.txt', 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("MODEL COMPARISON REPORT: CNN vs ResNet+Attention\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("="*70 + "\n\n")
    
    if len(results) >= 2:
        f.write("OVERALL METRICS:\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Metric':<15} {'CNN':<15} {'ResNet+Att':<15} {'Winner':<10}\n")
        f.write("-" * 70 + "\n")
        
        for metric_name, cnn_val, resnet_val in metrics:
            cnn_str = f"{cnn_val*100:.2f}%"
            resnet_str = f"{resnet_val*100:.2f}%"
            winner = "ResNet+Att" if resnet_val > cnn_val else ("CNN" if cnn_val > resnet_val else "Tie")
            f.write(f"{metric_name:<15} {cnn_str:<15} {resnet_str:<15} {winner:<10}\n")
        
        f.write(f"{'Loss':<15} {cnn_res['loss']:<15.4f} {resnet_res['loss']:<15.4f} {'ResNet+Att' if resnet_res['loss'] < cnn_res['loss'] else 'CNN':<10}\n")
        
        f.write("\n\nPER-CLASS ACCURACY:\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Class':<20} {'CNN':<12} {'ResNet+Att':<12} {'Better':<10}\n")
        f.write("-" * 70 + "\n")
        
        for i, class_name in enumerate(class_names):
            class_mask = y_test == i
            if np.sum(class_mask) > 0:
                cnn_class_acc = np.mean(cnn_pred_classes[class_mask] == y_test[class_mask])
                resnet_class_acc = np.mean(resnet_pred_classes[class_mask] == y_test[class_mask])
                
                cnn_str = f"{cnn_class_acc*100:.1f}%"
                resnet_str = f"{resnet_class_acc*100:.1f}%"
                better = "ResNet+Att" if resnet_class_acc > cnn_class_acc else ("CNN" if cnn_class_acc > resnet_class_acc else "Tie")
                
                f.write(f"{class_name:<20} {cnn_str:<12} {resnet_str:<12} {better:<10}\n")

print("✅ Report saved as: model_comparison_report.txt")

print("\n" + "="*70)
print("🎉 COMPARISON COMPLETE!")
print("="*70)
print("\n📁 Files created:")
print("   • model_comparison_report.txt")
print("\n💡 Both models are ready for deployment!")
print("="*70)
