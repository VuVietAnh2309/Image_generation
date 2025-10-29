# Facial Emotion Data Augmentation for Imbalanced Datasets

## Problem Statement

### The Challenge: Severely Imbalanced Emotion Datasets

Current facial emotion recognition (FER) datasets suffer from severe class imbalance, which significantly impacts model performance and generalization. This project addresses the data imbalance problem in popular FER datasets.

### Dataset Imbalance Statistics

**RAF-DB Dataset Distribution:**
```
Class 1 (Surprised):   1,290 samples (11.20%)
Class 2 (Fearful):       281 samples ( 2.44%) ⚠️ Severely underrepresented
Class 3 (Disgusted):     717 samples ( 6.22%) ⚠️ Underrepresented
Class 4 (Happy):       4,772 samples (41.42%) ✓ Majority class
Class 5 (Sad):         1,982 samples (17.20%)
Class 6 (Angry):         705 samples ( 6.12%) ⚠️ Underrepresented
Class 7 (Neutral):     2,524 samples (21.92%)
─────────────────────────────────────────────
Total:                11,271 samples

Imbalance Ratio: 17:1 (Happy vs Fearful)
```

**Similar issues exist in:**
- **FER-2013**: Happy (8,989) vs Disgusted (547) → 16:1 ratio
- **FER+**: Happy (7,215) vs Disgusted (436) → 17:1 ratio
- **AffectNet**: Happy (134k) vs Contempt (3.7k) → 36:1 ratio

### Impact on Model Performance

This severe imbalance causes:
- **Bias towards majority classes**: Models predict "Happy" for ambiguous cases
- **Poor minority class performance**: Low recall for Fearful, Disgusted, Angry
- **Reduced generalization**: Poor performance on real-world balanced scenarios
- **Unreliable metrics**: High overall accuracy but low per-class F1 scores

### Research Question

**Can we generate synthetic facial images with diverse emotions to balance the dataset while preserving identity and achieving realistic emotion expression?**

---

## Project Objective

**Generate high-quality synthetic facial emotion images to balance the dataset distribution**, enabling:

1. **Balanced training data** for emotion recognition models
2. **Improved minority class performance** (Fearful, Disgusted, Angry)
3. **Better model generalization** across all emotion categories
4. **Increased dataset size** without expensive manual annotation

### Target Distribution (After Augmentation)

```
Goal: ~4,500-5,000 samples per class

Class 1 (Surprised):   1,290 → 4,500 (+3,210 synthetic)
Class 2 (Fearful):       281 → 4,500 (+4,219 synthetic) 🎯 Priority
Class 3 (Disgusted):     717 → 4,500 (+3,783 synthetic) 🎯 Priority
Class 4 (Happy):       4,772 → 4,772 (no augmentation)
Class 5 (Sad):         1,982 → 4,500 (+2,518 synthetic)
Class 6 (Angry):         705 → 4,500 (+3,795 synthetic) 🎯 Priority
Class 7 (Neutral):     2,524 → 4,500 (+1,976 synthetic)
```

---

## Approach Overview

This project explores multiple approaches for emotion data augmentation:

### 1. Traditional Augmentation + Class Reweighting
**Baseline approach** using geometric and photometric transformations combined with loss reweighting.

**Techniques:**
- Horizontal flips, random crops, rotations
- Color jittering, brightness/contrast adjustment
- Gaussian noise, cutout augmentation
- Focal loss for minority classes
- SMOTE in feature space

**Pros:** Fast, no training required, proven effective
**Cons:** Limited diversity, no truly new facial expressions

### 2. Generative Adversarial Networks (GANs)
**Primary approach** using state-of-the-art GAN architectures for emotion transfer.

#### Option A: StarGAN-v2 (Recommended)
- Identity-preserving emotion transfer
- Pretrained on CelebA-HQ, fine-tuned on RAF-DB
- Fast inference, stable training
- Proven success in facial attribute manipulation

#### Option B: GANimation
- Action Unit (AU)-based emotion control
- Anatomically-aware transformations
- Fine-grained emotion manipulation

#### Option C: Custom Conditional GAN
- Trained from scratch on RAF-DB
- Fully customizable architecture
- Exploratory research direction

### 3. Diffusion Models
**Experimental approach** using Stable Diffusion for emotion-conditioned face generation.

**Methods tested:**
- Text-to-image with emotion prompts
- Image-to-image with emotion transfer
- ControlNet for structure-preserving generation

**Status:** Under evaluation for quality and identity preservation

---

## Repository Structure

```
Gen_image_emotion/
├── README.md                              # This file
├── ROADMAP_Emotion_Augmentation.md        # Detailed technical roadmap
│
├── DATASET/                               # Original datasets
│   ├── RAF-DB/
│   └── ...
│
├── train_labels.csv                       # Training labels (11,271 samples)
├── test_labels.csv                        # Test labels
│
├── notebooks/
│   ├── gen-image-emotion.ipynb           # Stable Diffusion experiments
│   ├── StarGAN_v2_Emotion_Transfer.ipynb # StarGAN-v2 implementation
│   ├── Colab_Emotion_Augmentation.ipynb  # Colab-compatible pipeline
│   ├── Kaggle_Emotion_Augmentation.ipynb # Kaggle-compatible pipeline
│   └── Advanced_Emotion_Transfer.ipynb   # Advanced techniques
│
├── requirements.txt                       # Dependencies
└── main.ipynb                            # Main analysis notebook
```

---

## Getting Started

### Prerequisites

```bash
Python 3.8+
PyTorch 2.0+
CUDA 11.8+ (for GPU acceleration)
```

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Gen_image_emotion

# Install dependencies
pip install -r requirements.txt
```

### Quick Start

**Option 1: Run on Google Colab (Recommended for beginners)**
1. Open `Colab_Emotion_Augmentation.ipynb`
2. Enable GPU runtime (Runtime → Change runtime type → GPU)
3. Run all cells sequentially

**Option 2: Run on Kaggle**
1. Upload `Kaggle_Emotion_Augmentation.ipynb`
2. Enable GPU accelerator
3. Add RAF-DB dataset
4. Run the notebook

**Option 3: Local Development**
1. Ensure CUDA-compatible GPU is available
2. Open `main.ipynb` or specific approach notebooks
3. Follow step-by-step instructions

---

## Methodology

### Phase 1: Data Analysis
- Analyze class distribution and imbalance ratios
- Visualize sample images per emotion category
- Identify quality issues and outliers

### Phase 2: Baseline Implementation
- Implement traditional augmentation pipeline
- Train baseline emotion classifier
- Establish performance benchmarks

### Phase 3: Generative Model Training
- Setup and test pretrained models
- Fine-tune on RAF-DB emotion dataset
- Validate identity preservation and emotion transfer quality

### Phase 4: Synthetic Data Generation
- Generate synthetic images for minority classes
- Filter low-quality generations
- Validate with emotion classifiers

### Phase 5: Evaluation
- Train classifier on augmented dataset
- Compare performance: baseline vs augmented
- Measure quality metrics (FID, IS)
- Analyze per-class performance improvements

---

## Evaluation Metrics

### Quantitative Metrics

1. **Classification Performance:**
   - Per-class Accuracy, Precision, Recall, F1-score
   - Overall accuracy and weighted F1
   - Confusion matrix analysis

2. **Generation Quality:**
   - Frechet Inception Distance (FID)
   - Inception Score (IS)
   - Structural Similarity Index (SSIM)

3. **Identity Preservation:**
   - Face verification accuracy (ArcFace/CosFace)
   - Facial landmark consistency

4. **Emotion Fidelity:**
   - Emotion classifier confidence scores
   - Human evaluation (if applicable)

### Qualitative Analysis

- Visual inspection of generated samples
- Comparison with original images
- Failure case analysis

---

## Expected Outcomes

### Short-term Goals (Week 1-2)
- [ ] Comprehensive dataset analysis
- [ ] Baseline traditional augmentation pipeline
- [ ] Initial synthetic generation experiments
- [ ] 5-10% improvement in minority class F1-scores

### Medium-term Goals (Week 3-4)
- [ ] StarGAN-v2 fine-tuned on RAF-DB
- [ ] 10,000+ high-quality synthetic images generated
- [ ] Balanced dataset ready for training
- [ ] 10-20% improvement in overall performance

### Long-term Goals (Month 2-3)
- [ ] State-of-the-art emotion recognition model
- [ ] Publishable research findings
- [ ] Open-source augmentation pipeline
- [ ] Generalization to FER-2013, AffectNet

---

## Related Work

### Key Papers

1. **RAF-DB Dataset:**
   - Li et al. (2017) "Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild"

2. **GAN-based Emotion Transfer:**
   - Choi et al. (2020) "StarGAN v2: Diverse Image Synthesis for Multiple Domains"
   - Pumarola et al. (2018) "GANimation: Anatomically-aware Facial Animation from a Single Image"

3. **Imbalanced Learning:**
   - Lin et al. (2017) "Focal Loss for Dense Object Detection"
   - Cui et al. (2019) "Class-Balanced Loss Based on Effective Number of Samples"

4. **Facial Emotion Recognition:**
   - Li et al. (2020) "Deep Facial Expression Recognition: A Survey"
   - Mollahosseini et al. (2017) "AffectNet: A Database for Facial Expression, Valuation, and Arousal Computing"

---

## Contributing

This is a research project. Contributions, suggestions, and discussions are welcome!

**To contribute:**
1. Fork the repository
2. Create a feature branch
3. Implement your approach
4. Submit a pull request with detailed explanation

---

## License

[Specify license here]

---

## Contact

[Your contact information]

---

## Acknowledgments

- **RAF-DB**: Li et al., University of Rochester
- **StarGAN-v2**: Clova AI Research, NAVER Corp
- **Stable Diffusion**: Stability AI

---

## Citation

If you use this work in your research, please cite:

```bibtex
[To be added upon publication]
```

---

**Last Updated:** October 2024
**Status:** Active Development
**Primary Focus:** StarGAN-v2 emotion transfer
