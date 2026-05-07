import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.ndimage as ndimage
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras import regularizers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, Conv2D, MaxPooling2D, Flatten, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

DATA_DIR = "data"
TEST_DIR = "test_data"
CLASSES = ["i4", "v6", "v8"]

CHUNK_DURATION = 1.0
SR = 44100
N_MELS = 64
HOP_LENGTH = 256
F_MAX = 1000       # Keep this low: forces model to ignore synthetic high-freq game audio
EXPECTED_SAMPLES = int(SR * CHUNK_DURATION)
EXPECTED_FRAMES = int(np.ceil(EXPECTED_SAMPLES / HOP_LENGTH))
STEP_SIZE = int(EXPECTED_SAMPLES / 2)

def generate_spectrogram(audio_chunk, sr):
    mel_spec = librosa.feature.melspectrogram(
        y=audio_chunk, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH, fmax=F_MAX, fmin=20
    )
    log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    
    if log_mel_spec.shape[1] < EXPECTED_FRAMES:
        pad_width = EXPECTED_FRAMES - log_mel_spec.shape[1]
        log_mel_spec = np.pad(log_mel_spec, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        log_mel_spec = log_mel_spec[:, :EXPECTED_FRAMES]
        
    spec_mean = np.mean(log_mel_spec)
    spec_std = np.std(log_mel_spec) + 1e-6 
    return (log_mel_spec - spec_mean) / spec_std

# --- FILE-WISE SPLIT: Prevents Data Leakage ---
def get_file_splits(data_dir, classes, val_size=0.2):
    train_files, val_files = [], []
    train_labels, val_labels = [], []
    
    for class_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir): continue
            
        files = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
                 if f.lower().endswith((".wav", ".mp3", ".flac", ".m4a"))]
        
        # Split the actual files, not the chunks
        cls_train, cls_val = train_test_split(files, test_size=val_size, random_state=42)
        
        train_files.extend(cls_train)
        train_labels.extend([class_idx] * len(cls_train))
        val_files.extend(cls_val)
        val_labels.extend([class_idx] * len(cls_val))
        
    return train_files, train_labels, val_files, val_labels

def process_chunks_from_files(file_list, label_list, augment=False):
    features, labels = [], []
    for filepath, class_idx in zip(file_list, label_list):
        y, _ = librosa.load(filepath, sr=SR)
        
        for i in range(0, len(y) - EXPECTED_SAMPLES, STEP_SIZE):
            chunk = y[i:i + EXPECTED_SAMPLES]
            features.append(generate_spectrogram(chunk, SR))
            labels.append(class_idx)
            
            # Heavier noise augmentation only on training data
            if augment:
                noise_amp = 0.025 * np.random.uniform() * np.amax(chunk) # Increased to 2.5%
                chunk_noise = chunk + noise_amp * np.random.normal(size=chunk.shape[0])
                features.append(generate_spectrogram(chunk_noise, SR))
                labels.append(class_idx)
                
    return np.array(features)[..., np.newaxis], np.array(labels)

print("Grouping files to prevent data leakage...")
train_f, train_l, val_f, val_l = get_file_splits(DATA_DIR, CLASSES)

print("Extracting Training Features (with aggressive noise)...")
X_train, y_train = process_chunks_from_files(train_f, train_l, augment=True)

print("Extracting Validation Features (clean)...")
X_val, y_val = process_chunks_from_files(val_f, val_l, augment=False)

model = Sequential([
    Input(shape=(N_MELS, EXPECTED_FRAMES, 1)),
    Conv2D(16, kernel_size=(3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    BatchNormalization(),
    
    Conv2D(32, kernel_size=(3, 3), activation='relu'), 
    MaxPooling2D(pool_size=(2, 2)),
    BatchNormalization(),
    Dropout(0.4), 
    
    Conv2D(64, kernel_size=(3, 3), activation='relu', name='last_conv',
           kernel_regularizer=regularizers.l2(0.01)), # Added L2
    
    Flatten(), # Re-instated: We must preserve the time axis to hear the firing rhythm
    Dense(128, activation='relu'),
    Dropout(0.5), # Heavy dropout to fight the sim memorization
    Dense(len(CLASSES), activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.0005), 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

print("\nTraining CNN (Validation Accuracy is now HONEST)...")
model.fit(X_train, y_train, epochs=100, batch_size=16, validation_data=(X_val, y_val),
          callbacks=[EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)], verbose=1)

def display_gradcam(filepath, trained_model, true_label, pred_label, conf):
    print(f"\n--- Grad-CAM on Missed File: {filepath} ---")
    y_audio, _ = librosa.load(filepath, sr=SR)
    chunk = y_audio[0:EXPECTED_SAMPLES]
    spec = generate_spectrogram(chunk, SR)
    
    X_new = np.array([spec])[..., np.newaxis]
    
    grad_model = tf.keras.models.Model(
        inputs=trained_model.inputs, 
        outputs=[trained_model.get_layer('last_conv').output, trained_model.outputs[0]]
    )

    with tf.GradientTape() as tape:
        inputs_tensor = tf.cast(X_new, tf.float32)
        last_conv_layer_output, preds = grad_model(inputs_tensor)
        pred_idx = np.argmax(preds[0])
        class_channel = preds[:, pred_idx]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    
    heatmap = last_conv_layer_output @ tf.expand_dims(pooled_grads, -1)
    heatmap = tf.maximum(tf.squeeze(heatmap), 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    
    zoom_factors = (spec.shape[0] / heatmap.shape[0], spec.shape[1] / heatmap.shape[1])
    heatmap_resized = ndimage.zoom(heatmap.numpy(), zoom_factors, order=1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(spec, origin='lower', aspect='auto', cmap='magma')
    plt.title(f"True: {true_label}")
    plt.ylabel("Frequency (Mel)")
    plt.xlabel("Time")
    
    plt.subplot(1, 2, 2)
    plt.imshow(spec, origin='lower', aspect='auto', cmap='magma')
    plt.imshow(heatmap_resized, origin='lower', aspect='auto', cmap='jet', alpha=0.5)
    plt.title(f"Grad-CAM (Predicted: {pred_label} {conf:.1f}%)")
    plt.ylabel("Frequency (Mel)")
    plt.xlabel("Time")
    
    plt.tight_layout()
    plt.show()

print("\n--- RUNNING FINAL TEST SUITE ---")
y_true_list, y_pred_list = [], []
first_miss = None

for class_idx, class_name in enumerate(CLASSES):
    class_dir = os.path.join(TEST_DIR, class_name)
    if not os.path.exists(class_dir): continue
        
    for filename in os.listdir(class_dir):
        if not filename.lower().endswith((".wav", ".mp3", ".flac", ".m4a")): continue
            
        filepath = os.path.join(class_dir, filename)
        y_audio, _ = librosa.load(filepath, sr=SR)
        
        features = [generate_spectrogram(y_audio[i:i + EXPECTED_SAMPLES], SR) 
                    for i in range(0, len(y_audio) - EXPECTED_SAMPLES, STEP_SIZE)]
        if not features: continue
            
        X_new = np.array(features)[..., np.newaxis] 
        
        chunk_predictions = model.predict(X_new, verbose=0)
        avg_probability = np.mean(chunk_predictions, axis=0)
        predicted_class_idx = np.argmax(avg_probability)
        predicted_class_name = CLASSES[predicted_class_idx]
        
        y_true_list.append(class_idx)
        y_pred_list.append(predicted_class_idx)
        
        if class_idx != predicted_class_idx and first_miss is None:
            first_miss = {
                "path": filepath, "true": class_name.upper(), 
                "pred": predicted_class_name.upper(), "conf": avg_probability[predicted_class_idx] * 100
            }

print("\n--- F1 SCORES & CLASSIFICATION REPORT ---")
print(classification_report(y_true_list, y_pred_list, target_names=[c.upper() for c in CLASSES]))

plt.figure(figsize=(6, 5))
sns.heatmap(confusion_matrix(y_true_list, y_pred_list), annot=True, fmt='d', cmap='Blues', 
            xticklabels=[c.upper() for c in CLASSES], yticklabels=[c.upper() for c in CLASSES])
plt.title('Confusion Matrix')
plt.ylabel('Actual Engine')
plt.xlabel('Predicted Engine')
plt.tight_layout()
plt.show()

if first_miss:
    display_gradcam(first_miss["path"], model, first_miss["true"], first_miss["pred"], first_miss["conf"])
else:
    print("\nNo misclassifications found to generate Grad-CAM!")
