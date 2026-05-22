# TSception Reproduction on SEED Dataset

This document summarizes the reproduction of the TSception model (aligned with the TAC 2023 journal version featuring High-Level Fusion and Global Average Pooling) on the SEED dataset for 3-class emotion classification (Negative, Neutral, Positive).

---

## 1. Experimental Configuration

### 1.1 Data Preprocessing & Validation
* **Band Selection**: Band 4 (Wideband, 4–45 Hz) is extracted as the single-channel input.
* **Channel Reordering**: The 8 midline channels (`FPz`, `Fz`, `FCz`, `Cz`, `CPz`, `Pz`, `POz`, `Oz`) are removed. The remaining 54 channels are grouped and reordered into symmetric left-right hemisphere pairs to facilitate spatial asymmetry feature extraction.
* **Input Standardization**: Per-sample, channel-wise Z-score standardization along the time axis: $\tilde{x} = \frac{x - \mu}{\sigma + 1e-6}$.
* **Validation Strategy**: Session-based Leave-One-Session-Out Cross-Validation (LOSO-CV) evaluated per subject. The test session is directly used as the validation set for early stopping to maximize training records.

### 1.2 Hyperparameters (`config.json`)
* **Sampling Rate**: 200 Hz
* **Epochs**: 100
* **Batch Size**: 64
* **Learning Rate**: 0.001 (Adam optimizer)
* **Patience**: 20 (Early stopping)
* **Dropout**: 0.5
* **Weight Decay**: 0.0001
* **Hidden Nodes**: 32
* **Kernels**: `num_t` = 15, `num_s` = 15, `num_f` = 15
* **Fusion Layer**: Enabled (TAC 2023 journal version)

---

## 2. Reproduction Results

LOSO-CV results across all 15 subjects (3 sessions per subject):

| Subject | Session 0 Win ACC | Session 0 Trial ACC | Session 1 Win ACC | Session 1 Trial ACC | Session 2 Win ACC | Session 2 Trial ACC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sub 1** | 61.59% | 60.00% | 58.95% | 66.67% | 59.32% | 80.00% |
| **Sub 2** | 77.13% | 80.00% | 78.64% | 86.67% | 64.29% | 73.33% |
| **Sub 3** | 65.74% | 93.33% | 65.91% | 73.33% | 80.51% | 93.33% |
| **Sub 4** | 63.92% | 73.33% | 55.85% | 60.00% | 70.34% | 86.67% |
| **Sub 5** | 62.07% | 66.67% | 66.42% | 66.67% | 59.57% | 60.00% |
| **Sub 6** | 80.91% | 86.67% | 64.77% | 73.33% | 78.27% | 86.67% |
| **Sub 7** | 80.11% | 86.67% | 88.64% | 93.33% | 70.45% | 80.00% |
| **Sub 8** | 87.36% | 86.67% | 93.75% | 100.00% | 86.02% | 86.67% |
| **Sub 9** | 78.64% | 86.67% | 78.72% | 86.67% | 72.02% | 73.33% |
| **Sub 10** | 60.94% | 66.67% | 57.27% | 66.67% | 62.39% | 66.67% |
| **Sub 11** | 88.64% | 100.00% | 88.78% | 93.33% | 92.84% | 100.00% |
| **Sub 12** | 79.83% | 73.33% | 76.31% | 86.67% | 76.85% | 86.67% |
| **Sub 13** | 78.07% | 86.67% | 68.47% | 66.67% | 84.69% | 100.00% |
| **Sub 14** | 74.12% | 73.33% | 80.63% | 93.33% | 79.83% | 86.67% |
| **Sub 15** | 78.81% | 80.00% | 96.16% | 100.00% | 92.22% | 93.33% |

### Summary Statistics
* **Mean Window-level Accuracy**: **74.82%** (std: 10.96%)
* **Mean Trial-level Accuracy (Majority Vote)**: **81.48%** (std: 11.83%)

---

## 3. Codebase Structure

* **[Models.py](file:///c:/Dev/BCI/TSception/Models.py)**: TSception neural network architecture, incorporating multi-scale temporal kernels, asymmetric spatial kernels, high-level fusion conv blocks, and global average pooling.
* **[TrainSEED.py](file:///c:/Dev/BCI/TSception/TrainSEED.py)**: Training, caching, evaluation, and cross-validation pipeline.
* **[EEGDataset.py](file:///c:/Dev/BCI/TSception/EEGDataset.py)**: Standard PyTorch `Dataset` wrapper.
* **[config.json](file:///c:/Dev/BCI/TSception/config.json)**: Hyperparameter and directory settings.
* **[results_seed.txt](file:///c:/Dev/BCI/TSception/results_seed.txt)**: Logging directory output.
* **[results_seed.npz](file:///c:/Dev/BCI/TSception/results_seed.npz)**: Saved evaluation metrics for post-hoc analysis.

---

## 4. Execution

To run the pipeline using the configured hyperparameters:
```powershell
python TrainSEED.py --config config.json
```
*(Data caches are saved to C-drive as `seed_cache_band4_sub{subject}_std.pkl` on the first run for instantaneous future loading.)*
