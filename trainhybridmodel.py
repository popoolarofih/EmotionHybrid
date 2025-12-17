print("--- Step 1: Training the Hybrid Deep Learning Model ---")

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import joblib
from pathlib import Path

# 1. Define training parameters
EPOCHS = 5 # Start with a reasonable number of epochs
BATCH_SIZE = 64 # Use a standard batch size

# ensure modeloutput dir exists
modeloutput = Path(__file__).parent / 'modeloutput'
modeloutput.mkdir(parents=True, exist_ok=True)

# Sanity checks (will raise informative errors if variables missing)
required_vars = ['hybrid_model',
                 'X_train_keras_padded', 'X_train_transformer_input_ids', 'X_train_transformer_attention_mask',
                 'y_train_encoded',
                 'X_val_keras_padded', 'X_val_transformer_input_ids', 'X_val_transformer_attention_mask',
                 'y_val_encoded']
missing = [v for v in required_vars if v not in globals()]
if missing:
    raise RuntimeError("Missing required variables in environment for training: " + ", ".join(missing))

# Training the hybrid_model
history = hybrid_model.fit(
    x=[X_train_keras_padded, X_train_transformer_input_ids, X_train_transformer_attention_mask],
    y=y_train_encoded,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(
        [X_val_keras_padded, X_val_transformer_input_ids, X_val_transformer_attention_mask],
        y_val_encoded
    )
)

print("Hybrid model training complete. Training history stored.")

# Save model weights and full model if possible
try:
    model_path = modeloutput / 'hybrid_model.h5'
    hybrid_model.save(str(model_path))
    print(f"Saved model to {model_path}")
except Exception as e:
    print("Could not save Keras model with .save():", e)

# Save training history (loss/metrics)
history_path = modeloutput / 'training_history.json'
with open(history_path, 'w') as f:
    json.dump(history.history, f)
print(f"Saved training history to {history_path}")

# Plot training/validation loss and accuracy if present
plt.figure(figsize=(10,4))
if 'loss' in history.history and 'val_loss' in history.history:
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend(); plt.title('Loss')
if 'accuracy' in history.history or 'acc' in history.history:
    acc_key = 'accuracy' if 'accuracy' in history.history else 'acc'
    val_acc_key = 'val_' + acc_key if ('val_' + acc_key) in history.history else 'val_acc'
    plt.subplot(1,2,2)
    plt.plot(history.history.get(acc_key, []), label='train_acc')
    plt.plot(history.history.get(val_acc_key, []), label='val_acc')
    plt.legend(); plt.title('Accuracy')
plt.tight_layout()
plot_path = modeloutput / 'training_plots.png'
plt.savefig(plot_path)
plt.close()
print(f"Saved training plots to {plot_path}")

# Evaluate on validation set and save metrics
y_val_pred_proba = hybrid_model.predict([X_val_keras_padded, X_val_transformer_input_ids, X_val_transformer_attention_mask])
# If outputs are probabilities for multi-class, take argmax
if y_val_pred_proba.ndim > 1 and y_val_pred_proba.shape[1] > 1:
    y_val_pred = np.argmax(y_val_pred_proba, axis=1)
else:
    # binary or single-logit
    y_val_pred = (y_val_pred_proba > 0.5).astype(int).flatten()

y_true = np.array(y_val_encoded).flatten()
acc = accuracy_score(y_true, y_val_pred)
prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_val_pred, average='weighted', zero_division=0)
metrics = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}
metrics_path = modeloutput / 'evaluation_metrics.json'
with open(metrics_path, 'w') as f:
    json.dump(metrics, f)
print(f"Saved evaluation metrics to {metrics_path}")
print("Evaluation metrics:", metrics)

# classification report and confusion matrix (save both)
report = classification_report(y_true, y_val_pred, output_dict=True, zero_division=0)
report_txt_path = modeloutput / 'classification_report.json'
with open(report_txt_path, 'w') as f:
    json.dump(report, f)
print(f"Saved classification report to {report_txt_path}")

cm = confusion_matrix(y_true, y_val_pred)
plt.figure(figsize=(6,5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.tight_layout()
cm_path = modeloutput / 'confusion_matrix.png'
plt.savefig(cm_path)
plt.close()
print(f"Saved confusion matrix to {cm_path}")

# Save label encoders or tokenizers if present in globals (best-effort)
for name in ['label_encoder', 'tokenizer', 'keras_tokenizer']:
    if name in globals():
        artifact_path = modeloutput / f'{name}.joblib'
        try:
            joblib.dump(globals()[name], artifact_path)
            print(f"Saved {name} to {artifact_path}")
        except Exception as e:
            print(f"Could not save {name} via joblib: {e}")

print("All artifacts saved to modeloutput.")