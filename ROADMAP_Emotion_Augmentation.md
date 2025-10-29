# ROADMAP: Facial Emotion Augmentation cho RAF-DB

## 📊 Bài toán:
- **Dataset**: RAF-DB (7 emotions, highly imbalanced)
- **Goal**: Generate synthetic images để balance dataset
- **Constraint**: Phải giữ identity, chỉ thay đổi emotion

---

## ❌ VẤN ĐỀ với các approaches đã thử:

### 1. Instruct-Pix2Pix (Đã test)
- ❌ Chất lượng kém, blur
- ❌ Identity không bảo toàn
- ❌ Emotion không chính xác
- **KẾT LUẬN**: KHÔNG KHẢ THI

### 2. ControlNet + Stable Diffusion (Đang thử)
- ❌ Dependency hell trên Kaggle
- ❌ Cần 8-10GB VRAM + install phức tạp
- ⚠️ Identity vẫn có thể thay đổi
- **KẾT LUẬN**: KHÓ DEPLOY, KẾT QUẢ KHÔNG CHẮC CHẮN

---

## ✅ HƯỚNG ĐI ĐÚNG ĐẮN (Technical & Practical)

### **OPTION 1: StarGAN-v2** ⭐⭐⭐⭐⭐ (KHUYẾN NGHỊ)

**Tại sao chọn:**
- ✅ Được thiết kế riêng cho facial attribute transfer
- ✅ Identity preservation xuất sắc
- ✅ Có pretrained models trên CelebA-HQ
- ✅ Nhanh (real-time inference)
- ✅ Code stable, không dependency hell
- ✅ Đã có papers về emotion transfer

**Architecture:**
```
[Source Image] → [Encoder] → [Latent Code]
                                    ↓
                    [Style Code từ Target Emotion]
                                    ↓
                            [Generator]
                                    ↓
                    [Generated Image với new emotion]
```

**Implementation Plan:**

#### Phase 1: Setup & Test (1-2 ngày)
1. Clone StarGAN-v2 repo
2. Download pretrained weights (CelebA-HQ)
3. Test inference trên RAF-DB samples
4. Verify identity preservation

#### Phase 2: Fine-tune (3-5 ngày)
1. Prepare RAF-DB theo format StarGAN-v2
2. Fine-tune decoder trên RAF-DB emotions
3. Freeze encoder (preserve learned identity features)
4. Train với emotion classification loss

#### Phase 3: Generation (1 ngày)
1. Generate minority class images
2. Validate với emotion classifier
3. Filter low-quality outputs

**Pros:**
- ✅ Technical sound
- ✅ Proven approach (nhiều papers)
- ✅ Realistic timeline
- ✅ No dependency issues

**Cons:**
- ⚠️ Cần fine-tune (not zero-shot)
- ⚠️ Cần 1-2 GPU days training

---

### **OPTION 2: GANimation** ⭐⭐⭐⭐

**Tại sao:**
- ✅ Sử dụng Action Units (AUs) - chính xác hơn
- ✅ Anatomically-aware
- ✅ Identity preservation tốt
- ✅ Có pretrained models

**Architecture:**
```
[Image] → [AU Encoder] → [Current AUs]
                              ↓
                    [Target AUs (emotion)]
                              ↓
                        [Generator]
                              ↓
                    [New Image]
```

**Pros:**
- ✅ Controllable (AU-level control)
- ✅ Identity preservation
- ✅ Anatomically correct

**Cons:**
- ⚠️ AU annotation cần thiết (có thể dùng OpenFace extract)
- ⚠️ Phức tạp hơn StarGAN

---

### **OPTION 3: Simple GAN (AttGAN, GANimation)** ⭐⭐⭐

**Approach:**
- Train simple conditional GAN trên RAF-DB
- Encoder: Extract identity + emotion features
- Decoder: Reconstruct với new emotion
- Discriminator: Real/fake + emotion classification

**Pros:**
- ✅ Simple, dễ implement
- ✅ Custom cho RAF-DB
- ✅ Full control

**Cons:**
- ⚠️ Cần train from scratch (1-2 weeks)
- ⚠️ Cần tuning nhiều
- ⚠️ Không guarantee quality ngay

---

### **OPTION 4: Traditional Augmentation + Classifier Reweighting** ⭐⭐⭐

**Không generate, mà dùng techniques khác:**

1. **Traditional augmentation**:
   - Horizontal flip
   - Random crop
   - Color jitter
   - Gaussian noise
   - → 2x data

2. **Class reweighting**:
   - Loss weights inversely proportional to class frequency
   - Focal loss cho minority classes

3. **Oversampling**:
   - SMOTE trong feature space
   - Duplicate minority samples với augmentation

**Pros:**
- ✅ Đơn giản, chạy ngay
- ✅ Không cần GPU training
- ✅ Proven effective trong nhiều papers

**Cons:**
- ⚠️ Không tạo truly new data
- ⚠️ Improvement có thể limited

---

## 🎯 KHUYẾN NGHỊ CUỐI CÙNG

### **TIMELINE DỰ ÁN**

#### **Week 1: Quick Win**
→ **Implement Option 4** (Traditional + Reweighting)
- 1 ngày: Implement augmentation pipeline
- 1 ngày: Train baseline emotion classifier
- 1 ngày: Evaluate & benchmark

**Expected**: +5-10% accuracy improvement

#### **Week 2-3: Proper Solution**
→ **Implement StarGAN-v2**
- 2 ngày: Setup & test pretrained
- 3 ngày: Fine-tune trên RAF-DB
- 2 ngày: Generate & validate

**Expected**: +10-20% improvement + synthetic dataset

#### **Week 4: Polish (Optional)**
- Ensemble models
- Test-time augmentation
- Hyperparameter tuning

---

## 📦 DELIVERABLES

### Notebook 1: `01_Baseline_Traditional.ipynb`
- Traditional augmentation
- Class reweighting
- Baseline classifier
- **Output**: Baseline accuracy

### Notebook 2: `02_StarGAN_v2_Emotion.ipynb`
- StarGAN-v2 setup
- Fine-tuning code
- Generation pipeline
- **Output**: Augmented dataset

### Notebook 3: `03_Final_Evaluation.ipynb`
- Comparison: baseline vs augmented
- Quality metrics (FID, IS)
- Emotion classification accuracy
- **Output**: Final report

---

## 🛠️ TECHNICAL STACK (No Dependency Hell)

```
Core:
- PyTorch 2.0+
- torchvision
- PIL
- numpy

For StarGAN:
- munch (config)
- tqdm (progress)

For Evaluation:
- scikit-learn
- matplotlib

NO diffusers, NO transformers, NO huggingface complications!
```

---

## 📚 REFERENCES

### StarGAN-v2:
- Paper: https://arxiv.org/abs/1912.01865
- Code: https://github.com/clovaai/stargan-v2
- Pretrained: Available on GitHub

### GANimation:
- Paper: https://arxiv.org/abs/1807.09251
- Code: https://github.com/albertpumarola/GANimation

### Emotion Recognition with Imbalanced Data:
- "Reliable Crowdsourcing and Deep Locality-Preserving Learning" (RAF-DB paper)
- "Curriculum Learning for Imbalanced Data"

---

## ❓ DECISION TIME

Bạn muốn tôi implement approach nào?

1. **Quick & Safe**: Traditional + Reweighting (1 ngày, chắc chắn work)
2. **Proper Solution**: StarGAN-v2 (1 tuần, high quality)
3. **Research**: Custom GAN (2-3 tuần, exploratory)

Tôi sẽ tạo notebook complete cho approach bạn chọn!
