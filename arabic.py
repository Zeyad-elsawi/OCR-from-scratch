import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import kagglehub
import easyocr
import albumentations as A
from torch.utils.data import Dataset, DataLoader
from torch.nn import CTCLoss

# ============================================
# 1. CONFIGURATION
# ============================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Using Device: {DEVICE}")

# Standard Arabic Charset
ARABIC_CHARS = "0123456789٠١٢٣٤٥٦٧٨٩ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأؤإئبة ./-:%(),!"
CHARACTERS = sorted(list(set(ARABIC_CHARS)))
char2idx = {c: i+1 for i, c in enumerate(CHARACTERS)}
idx2char = {i+1: c for i, c in enumerate(CHARACTERS)}
NUM_CLASSES = len(CHARACTERS) + 1

IMG_HEIGHT = 32
IMG_WIDTH = 280
BATCH_SIZE = 64
EPOCHS = 15  
DATA_DIR = "arabic_real_data"

# ============================================
# 2. DATASET PREPARATION
# ============================================
def prepare_real_dataset(output_dir):
    if os.path.exists(output_dir) and os.path.exists(os.path.join(output_dir, "labels.txt")):
        print(f"✅ Dataset ready at '{output_dir}'.")
        return

    print(f"⬇️ Downloading dataset...")
    path = kagglehub.dataset_download("humansintheloop/arabic-documents-ocr-dataset")
    
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    labels_file_path = os.path.join(output_dir, "labels.txt")
    
    print(f"👀 Initializing EasyOCR...")
    reader = easyocr.Reader(['ar'], gpu=(DEVICE.type == 'cuda'))

    image_paths = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.lower().endswith(('.jpg', '.png')):
                image_paths.append(os.path.join(root, file))
    
    count = 0
    with open(labels_file_path, "w", encoding="utf-8") as f:
        for idx, img_path in enumerate(image_paths):
            if idx > 1000: break 
            try:
                img = cv2.imread(img_path)
                if img is None: continue
                results = reader.readtext(img)
                for (bbox, text, prob) in results:
                    if prob < 0.4: continue 
                    clean_text = "".join([c for c in text if c in char2idx])
                    if len(clean_text) < 2: continue
                    (tl, tr, br, bl) = bbox
                    x_min, x_max = max(0, int(min(tl[0], bl[0]))), min(img.shape[1], int(max(tr[0], br[0])))
                    y_min, y_max = max(0, int(min(tl[1], tr[1]))), min(img.shape[0], int(max(bl[1], br[1])))
                    crop = img[y_min:y_max, x_min:x_max]
                    if crop.size == 0 or crop.shape[0] < 5: continue
                    
                    crop_filename = f"crop_{count}.jpg"
                    cv2.imwrite(os.path.join(images_dir, crop_filename), crop)
                    f.write(f"{crop_filename},{clean_text}\n")
                    count += 1
            except: continue
    print(f"✅ Prepared {count} samples.")

# ============================================
# 3. PROCESSING
# ============================================
def resize_pad_arabic(img, target_w=280, target_h=32):
    h, w = img.shape
    scale = target_h / h
    new_w = int(w * scale)
    if new_w <= 0: new_w = 1
    resized = cv2.resize(img, (new_w, target_h))
    if new_w > target_w: resized = resized[:, :target_w]; new_w = target_w
    padded = np.ones((target_h, target_w), dtype=np.float32) * 255
    padded[:, :new_w] = resized
    return (1.0 - (padded / 255.0))

# Standard Augmentation
train_transform = A.Compose([
    A.Rotate(limit=3, p=0.4, border_mode=cv2.BORDER_REPLICATE),
    A.GaussNoise(p=0.2),
    A.Blur(blur_limit=3, p=0.2),
])

class RuggedArabicDataset(Dataset):
    def __init__(self, root_dir, labels_file, transform=None):
        self.root_dir = os.path.join(root_dir, "images")
        self.data = []
        self.transform = transform
        with open(labels_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    self.data.append((parts[0], ",".join(parts[1:])))

    def __len__(self): return len(self.data)
    
    def __getitem__(self, idx):
        img_name, text = self.data[idx]
        img = cv2.imread(os.path.join(self.root_dir, img_name))
        if img is None: return torch.zeros((1, 32, 280)), torch.IntTensor([1]), ""
        
        if self.transform:
            img = self.transform(image=img)['image']
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        processed = resize_pad_arabic(gray, IMG_WIDTH, IMG_HEIGHT)
        
        # --- THE FIX IS HERE ---
        # We do NOT use arabic_reshaper because it creates characters we don't know.
        # We simply REVERSE the string so "ABC" becomes "CBA" (Left-to-Right for the CNN).
        visual_text = text[::-1]
        
        encoded = [char2idx[c] for c in visual_text if c in char2idx]
        if not encoded: encoded = [1]
        
        return torch.FloatTensor(processed).unsqueeze(0), torch.IntTensor(encoded), visual_text

def collate_fn(batch):
    images, targets, texts = zip(*batch)
    images = torch.stack(images, 0)
    target_lengths = torch.IntTensor([len(t) for t in targets])
    targets_flat = torch.cat(targets)
    return images, targets_flat, target_lengths, texts

# ============================================
# 4. MODEL
# ============================================
class CRNN(nn.Module):
    def __init__(self, nc):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.rnn = nn.Sequential(nn.LSTM(512 * 4, 256, bidirectional=True, batch_first=True))
        self.fc = nn.Linear(256 * 2, nc)

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.permute(0, 3, 1, 2).reshape(b, w, c * h)
        output, _ = self.rnn(conv)
        return self.fc(output).permute(1, 0, 2)

def decode_prediction(pred):
    pred = torch.argmax(pred.permute(1, 0, 2), 2).cpu().numpy()[0]
    decoded = []
    prev = 0
    for idx in pred:
        if idx != 0 and idx != prev: decoded.append(idx2char[idx])
        prev = idx
    # Reverse back for display
    return "".join(decoded)[::-1] 

# ============================================
# 5. EXECUTION
# ============================================
def clean_broken_labels(path):
    with open(path, 'r', encoding='utf-8') as f: lines = f.readlines()
    if lines and (len(lines[-1].split(',')) < 2):
        print(f"🧹 Fixing labels: Removed {lines[-1].strip()}")
        with open(path, 'w', encoding='utf-8') as f: f.writelines(lines[:-1])

if __name__ == "__main__":
    prepare_real_dataset(DATA_DIR)
    clean_broken_labels(os.path.join(DATA_DIR, "labels.txt"))
    
    full_ds = RuggedArabicDataset(DATA_DIR, os.path.join(DATA_DIR, "labels.txt"), transform=train_transform)
    train_size = int(0.9 * len(full_ds))
    train_ds, test_ds = torch.utils.data.random_split(full_ds, [train_size, len(full_ds) - train_size])
    test_ds.dataset.transform = None 
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)
    
    model = CRNN(NUM_CLASSES).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.0001) 
    criterion = CTCLoss(blank=0, zero_infinity=True)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    print(f"🚀 Training on {len(train_ds)} samples with CORRECTED LABELS")
    best_loss = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for i, (imgs, targets, target_lens, _) in enumerate(train_loader):
            imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            preds = model(imgs)
            input_lens = torch.full((imgs.size(0),), preds.size(0), dtype=torch.long).to(DEVICE)
            loss = criterion(preds.log_softmax(2), targets, input_lens, target_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            train_loss += loss.item()
            
            # Show live preview every 100 batches
            if i % 100 == 0:
                print(f"   Preview: '{decode_prediction(preds)}'")

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, targets, target_lens, _ in test_loader:
                imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
                preds = model(imgs)
                input_lens = torch.full((imgs.size(0),), preds.size(0), dtype=torch.long).to(DEVICE)
                val_loss += criterion(preds.log_softmax(2), targets, input_lens, target_lens).item()
        
        avg_val = val_loss/len(test_loader)
        scheduler.step(avg_val)
        print(f"Epoch {epoch+1}: Train {train_loss/len(train_loader):.4f} | Val {avg_val:.4f}")
        
        if avg_val < best_loss:
            best_loss = avg_val
            torch.save(model.state_dict(), "arabic_real_crnn.pth")
            print("   💾 Saved Best Model")