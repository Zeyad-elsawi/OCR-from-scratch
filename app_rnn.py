import os
import cv2
import csv
import json
import random
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn import CTCLoss
from sklearn.model_selection import train_test_split

# ============================================
# 1. CONFIGURATION
# ============================================
# GPU CONFIGURATION
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Device: {DEVICE}")

# PATHS
BATCH1_PATH = r"C:\Users\Zeyad Elsawi\Desktop\Cubic\OCR\batch_1"
SROIE_PATH = r"C:\Users\Zeyad Elsawi\Desktop\Cubic\OCR\SROIE2019"
LOCAL_SROIE_PATH = r"C:\Users\Zeyad Elsawi\Desktop\Cubic\OCR\sroie_local"

IMG_OUT_DIR = os.path.join(LOCAL_SROIE_PATH, "img")
ENTITIES_OUT_DIR = os.path.join(LOCAL_SROIE_PATH, "entities")
LINE_CROPS_ROOT = os.path.join(LOCAL_SROIE_PATH, "line_crops")
LINE_CROPS_IMG_DIR = os.path.join(LINE_CROPS_ROOT, "img")
LINE_CROPS_LABELS_CSV = os.path.join(LINE_CROPS_ROOT, "labels.csv")

for p in [IMG_OUT_DIR, ENTITIES_OUT_DIR, LINE_CROPS_IMG_DIR]:
    os.makedirs(p, exist_ok=True)

# OCR CONFIG
IMG_WIDTH = 200
IMG_HEIGHT = 32
MAX_TEXT_LEN = 25
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

# CHARSETS (CTC Blank is usually index 0)
CHARACTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
# We reserve 0 for the CTC "blank" token, so we shift characters by +1
idx2char = {i+1: c for i, c in enumerate(CHARACTERS)}
char2idx = {c: i+1 for i, c in enumerate(CHARACTERS)}
NUM_CLASSES = len(CHARACTERS) + 1  # +1 for blank

# ============================================
# 2. DATASET MIGRATION TOOLS (Your original logic)
# ============================================
def build_line_crops_from_sroie_boxes():
    """Builds clean dataset from SROIE coordinates."""
    train_img_dir = os.path.join(SROIE_PATH, "train", "img")
    train_box_dir = os.path.join(SROIE_PATH, "train", "box")
    
    if not os.path.exists(train_img_dir):
        print("⚠️ SROIE train dir not found. Skipping build.")
        return

    img_files = [f for f in os.listdir(train_img_dir) if f.endswith('.jpg')]
    print(f"🧱 Building line crops from {len(img_files)} images...")
    
    with open(LINE_CROPS_LABELS_CSV, "w", encoding="utf-8", newline="") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow(["image", "text"])
        
        count = 0
        for img_file in img_files:
            base = os.path.splitext(img_file)[0]
            box_path = os.path.join(train_box_dir, base + ".txt")
            img_path = os.path.join(train_img_dir, img_file)
            
            if not os.path.exists(box_path): continue
            
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            h_img, w_img = img.shape
            
            with open(box_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    parts = line.strip().split(",")
                    if len(parts) < 9: continue
                    
                    try:
                        coords = list(map(int, parts[:8]))
                        text = ",".join(parts[8:]).strip()
                    except: continue
                    
                    if not text: continue
                    
                    xs = coords[0::2]
                    ys = coords[1::2]
                    x1, x2 = max(0, min(xs)), min(w_img, max(xs))
                    y1, y2 = max(0, min(ys)), min(h_img, max(ys))
                    
                    if x2<=x1 or y2<=y1: continue
                    
                    crop = img[y1:y2, x1:x2]
                    save_name = f"{base}_{idx}.png"
                    cv2.imwrite(os.path.join(LINE_CROPS_IMG_DIR, save_name), crop)
                    writer.writerow([save_name, text])
                    count += 1
    print(f"✅ Generated {count} line crops.")

if not os.path.exists(LINE_CROPS_LABELS_CSV):
    build_line_crops_from_sroie_boxes()

# ============================================
# 3. PREPROCESSING (FIX #1: Padding Resize)
# ============================================
def resize_with_padding(img, target_w=200, target_h=32):
    """
    1. Resizes image to height 32
    2. Inverts colors (White Text / Black Background)
    3. Pads with 0 (Black) to match the new background
    """
    h, w = img.shape
    scale = target_h / h
    new_w = int(w * scale)
    if new_w <= 0: new_w = 1
    
    resized = cv2.resize(img, (new_w, target_h))
    
    # If the resized width is larger than target, crop it
    if new_w > target_w:
        resized = resized[:, :target_w]
        new_w = target_w
        
    # INVERT COLORS: Make background 0 and text 1
    # 255 (white bg) -> 0.0
    # 0 (black text) -> 1.0
    normalized = 1.0 - (resized.astype(np.float32) / 255.0)
    
    # Create canvas (0.0 is now black background)
    padded = np.zeros((target_h, target_w), dtype=np.float32)
    padded[:, :new_w] = normalized
    
    return padded
# ============================================
# 4. PYTORCH DATASET & DATALOADER
# ============================================
class OCRDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.root_dir = root_dir
        self.data = []
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if len(row['text']) > 0:
                    self.data.append(row)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_name = self.data[idx]['image']
        text = self.data[idx]['text']
        img_path = os.path.join(self.root_dir, img_name)
        
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None: raise Exception("Img not found")
            img = resize_with_padding(img, IMG_WIDTH, IMG_HEIGHT)
            # Add channel dimension: (H, W) -> (1, H, W)
            img = np.expand_dims(img, axis=0)
        except:
            # Return dummy if failed
            img = np.zeros((1, IMG_HEIGHT, IMG_WIDTH), dtype=np.float32)
            text = ""
            
        # Encode Text
        encoded = [char2idx.get(c, 0) for c in text]
        
        return torch.FloatTensor(img), torch.IntTensor(encoded), text

def collate_fn(batch):
    images, targets, texts = zip(*batch)
    images = torch.stack(images, 0)
    
    # Concatenate all targets for CTC Loss
    target_lengths = torch.IntTensor([len(t) for t in targets])
    targets_flat = torch.cat(targets)
    
    return images, targets_flat, target_lengths, texts

# Load Data
dataset = OCRDataset(LINE_CROPS_LABELS_CSV, LINE_CROPS_IMG_DIR)
train_size = int(0.9 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ============================================
# 5. MODEL ARCHITECTURE (FIX #2: CRNN)
# ============================================
class CRNN(nn.Module):
    def __init__(self, img_h, nc, nh):
        super(CRNN, self).__init__()
        
        # CNN: VGG-style
        # Input: 1 x 32 x 200
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2), # 64x16x100
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2), # 128x8x50
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True), # 256x8x50
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1)), # 256x4x50 (Pool H only)
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True), # 512x4x50
        )
        
        # RNN
        # We flatten height into channels: 512 * 4 = 2048 input features to RNN
        self.rnn = nn.Sequential(
            nn.LSTM(2048, nh, bidirectional=True, batch_first=True),
        )
        
        # Classifier
        self.fc = nn.Linear(nh * 2, nc) # Bidirectional * 2

    def forward(self, x):
        # x: b, 1, 32, 200
        conv = self.cnn(x) # b, 512, 4, 50
        
        b, c, h, w = conv.size()
        
        # Reshape for RNN: (Batch, Width, Channels * Height)
        # Permute to (b, w, c, h) -> (b, w, c*h)
        conv = conv.permute(0, 3, 1, 2) 
        conv = conv.reshape(b, w, c * h) # b, 50, 2048
        
        output, _ = self.rnn(conv) # b, 50, nh*2
        output = self.fc(output)   # b, 50, nc
        
        # Rearrange for CTC Loss: (Sequence Length, Batch, Class)
        output = output.permute(1, 0, 2) # 50, b, nc
        
        return output

# Initialize Model
model = CRNN(IMG_HEIGHT, NUM_CLASSES, 256).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = CTCLoss(blank=0, zero_infinity=True) # FIX #3: CTC Loss

# ============================================
# 6. TRAINING LOOP
# ============================================
def decode_predictions(preds):
    """Greedy Decoder"""
    preds = preds.permute(1, 0, 2) # Back to (B, T, C)
    preds = torch.argmax(preds, 2)
    preds = preds.cpu().numpy()
    
    decoded_texts = []
    for sequence in preds:
        decoded = []
        prev_char = 0
        for idx in sequence:
            if idx != 0 and idx != prev_char:
                decoded.append(idx2char[idx])
            prev_char = idx
        decoded_texts.append(''.join(decoded))
    return decoded_texts

print("🚀 Starting Training...")
best_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    
    for images, targets, target_lengths, _ in train_loader:
        images = images.to(DEVICE)
        targets = targets.to(DEVICE)
        
        optimizer.zero_grad()
        preds = model(images) # (T, B, C)
        
        # Input lengths = Sequence Length (50) for every batch item
        input_lengths = torch.full(size=(images.size(0),), fill_value=50, dtype=torch.long).to(DEVICE)
        
        loss = criterion(preds.log_softmax(2), targets, input_lengths, target_lengths)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        
    avg_loss = train_loss / len(train_loader)
    
    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, targets, target_lengths, _ in test_loader:
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            preds = model(images)
            input_lengths = torch.full(size=(images.size(0),), fill_value=50, dtype=torch.long).to(DEVICE)
            v_loss = criterion(preds.log_softmax(2), targets, input_lengths, target_lengths)
            val_loss += v_loss.item()
            
    avg_val_loss = val_loss / len(test_loader)
    
    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
    
    if avg_val_loss < best_loss:
        best_loss = avg_val_loss
        torch.save(model.state_dict(), "best_crnn.pth")
        print("  💾 Model Saved!")

# ============================================
# 7. INFERENCE PIPELINE (EasyOCR Detect + PyTorch Recog)
# ============================================
try:
    import easyocr
    reader = easyocr.Reader(['en'], gpu=True)
    HAS_EASYOCR = True
except:
    HAS_EASYOCR = False

def predict_receipt(image_path):
    if not HAS_EASYOCR: return "EasyOCR not installed"
    
    model.load_state_dict(torch.load("best_crnn.pth", map_location=DEVICE))
    model.eval()
    
    # 1. Detect
    img_bgr = cv2.imread(image_path)
    if img_bgr is None: return "Image not found"
    
    results = reader.readtext(img_bgr) # [[bbox, text, conf], ...]
    
    # Sort top-to-bottom
    results = sorted(results, key=lambda r: r[0][0][1])
    
    final_output = []
    
    print(f"\nScanning: {os.path.basename(image_path)}")
    for (bbox, easy_text, conf) in results:
        # 2. Crop
        (tl, tr, br, bl) = bbox
        x_min, x_max = int(min(tl[0], bl[0])), int(max(tr[0], br[0]))
        y_min, y_max = int(min(tl[1], tr[1])), int(max(bl[1], br[1]))
        
        crop = img_bgr[y_min:y_max, x_min:x_max]
        if crop.size == 0: continue
        
        # 3. Preprocess
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        processed = resize_with_padding(gray, IMG_WIDTH, IMG_HEIGHT)
        tensor_img = torch.FloatTensor(processed).unsqueeze(0).unsqueeze(0).to(DEVICE)
        
        # 4. Predict
        with torch.no_grad():
            pred = model(tensor_img)
            decoded = decode_predictions(pred)[0]
            
        print(f"   Detected: {decoded:<20} (EasyOCR saw: {easy_text})")
        final_output.append(decoded)
        
    return "\n".join(final_output)

# Example Usage after training
print("\n✅ Training Complete. Testing on a sample image if available...")
sample_files = [f for f in os.listdir(IMG_OUT_DIR) if f.endswith('.jpg')]
if sample_files:
    test_path = os.path.join(IMG_OUT_DIR, sample_files[0])
    predict_receipt(test_path)