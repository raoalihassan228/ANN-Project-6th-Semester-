# 🪙 Crypto Quants — ANN Classification Project

> Predicting cryptocurrency price direction (Up / Down) using Artificial Neural Network techniques applied to real market data from CoinMarketCap.

---

## 👥 Group Members

| Name | Registration No. |
|------|-----------------|
| Ali Hassan | F22BDATS1M02039 |
| Afraz Bhutta | F23BDATS1M02022 |
| Inam Bari | F23BDATS1M02044 |
| Iftikhar Nafees | F23BDATS1M02045 |

---

## 📂 Dataset

**Name:** Crypto Quants Dataset  
**Source:** [Kaggle — emranalbiek/crypto-quants-dataset](https://www.kaggle.com/datasets/emranalbiek/crypto-quants-dataset/data)

### Overview

The dataset contains historical snapshot data for **95,100 cryptocurrencies** collected from CoinMarketCap. It covers a wide range of market metrics — from price and volume to market cap dominance and percent changes over multiple time frames.

| Property | Detail |
|----------|--------|
| Total Rows | 95,100 |
| Total Columns | 38 |
| Source | CoinMarketCap via Kaggle |
| Data Type | Tabular / Market Metrics |

### Key Features Used

We selected **15 numeric features** most relevant to price movement prediction:

- `quote.USD.percent_change_1h` — price change in last 1 hour
- `quote.USD.percent_change_24h` — price change in last 24 hours *(used as target)*
- `quote.USD.percent_change_7d / 30d / 60d / 90d` — longer-term trends
- `quote.USD.volume_24h` — trading volume
- `quote.USD.market_cap` — market capitalisation
- `quote.USD.market_cap_dominance` — dominance in overall market
- `circulating_supply`, `total_supply` — supply metrics
- `num_market_pairs`, `cmc_rank` — market presence indicators

### Target Variable

We created a **binary classification target** from the `percent_change_24h` column:

- `1` → Price went **Up** (change ≥ 0)
- `0` → Price went **Down** (change < 0)

---

## 🧪 How the Notebook Works

The Jupyter notebook (`crypto_ann_models.ipynb`) follows a clean step-by-step pipeline:

### 1. 📦 Setup & Imports
All required libraries are imported — TensorFlow/Keras for models, Scikit-learn for preprocessing and metrics, Pandas/NumPy for data handling, and Matplotlib/Seaborn for visualisation.

### 2. 📂 Load Dataset
The CSV is loaded directly. If the file is not present, the notebook falls back to synthetic demo data so the pipeline can still be tested end-to-end.

### 3. 🔍 Exploratory Data Analysis
- Feature distributions are plotted as histograms
- Missing value counts are checked
- Class balance (Up vs Down) is visualised

### 4. ⚙️ Preprocessing
Steps applied to clean and prepare the data:
- **Median imputation** for missing values
- **Outlier clipping** at ±5 IQR to remove extreme values
- **Standard scaling** to normalise all features to the same range
- **Stratified train/val/test split** → 70% / 15% / 15%

### 5. 🏗️ Model Building
Four models are defined and built using Keras — ANN (baseline), CNN, LSTM, and Transformer.

### 6. 🚀 Training
Each model is trained with:
- **Early Stopping** — stops if validation loss doesn't improve for 7 epochs
- **ReduceLROnPlateau** — reduces learning rate when training plateaus
- Batch size of 512 for efficient training

### 7. 📊 Evaluation
After training, each model is evaluated on the held-out test set with full metrics and confusion matrices.

### 8. 📈 Visualisations
- Training loss & accuracy curves for all 4 models
- Side-by-side confusion matrices
- Grouped bar chart comparing all metrics
- Radar chart for overall comparison

---

## 🤖 Models Used

### 1. ANN — Multilayer Perceptron (Baseline)

A standard fully-connected neural network used as a baseline to compare other models against.

**Architecture:** `Dense(256) → BatchNorm → Dropout → Dense(128) → Dense(64) → Output`

**Why used:** ANN is the foundation of all deep learning. It learns non-linear relationships between features that simple models like logistic regression cannot. It serves as the performance baseline — if other models can't beat it, they're not worth the complexity.

---

### 2. CNN — 1D Convolutional Neural Network

A 1D CNN that treats the feature vector as a sequence and applies convolutional filters to detect local patterns.

**Architecture:** `Conv1D(64) → Conv1D(128) → MaxPool → Conv1D(256) → GlobalAvgPool → Dense → Output`

**Why used on this dataset:** Crypto market data contains features that are related to each other positionally — for example, short-term changes (1h, 24h) are grouped separately from long-term ones (30d, 60d, 90d). The CNN's filters can automatically pick up these local groupings without being told about them explicitly. This is why CNN performs best on this data — it finds hidden correlations between nearby features.

**Result:** ✅ Best overall model — 97% accuracy, 0.9767 F1 Score

---

### 3. LSTM — Long Short-Term Memory (HAM)

An LSTM-based model that reads the feature vector as a sequence, using memory cells to retain and forget information selectively.

**Architecture:** `LSTM(128, return_sequences) → LSTM(64) → Dense → Output`

**Why used:** LSTM is designed to capture sequential dependencies. In our setup, features are ordered by time horizon (1h → 24h → 7d → 30d → ...). The LSTM can learn which time-frame signals matter more for predicting 24h movement — for example, it can learn that the 1h and 7d changes together are a stronger signal than 30d change alone.

**Result:** Strong recall (100%) meaning it correctly catches almost all "Up" cases, though overall accuracy is lower.

---

### 4. Transformer

A Transformer encoder that uses Multi-Head Self-Attention to weigh the importance of each feature relative to all others simultaneously.

**Architecture:** `Linear Projection → Positional Encoding → 2× Encoder Blocks → GlobalAvgPool → Dense → Output`

**Why used:** The Transformer's attention mechanism is ideal when you don't know in advance which features will matter most. Instead of processing features in order, it looks at all features at once and decides which combinations are most informative. For crypto data — where sometimes volume matters more, sometimes market cap dominance does — this flexibility is very useful.

**Result:** Balanced performance across all metrics with 51% accuracy on synthetic data, improves significantly on real data.

---

## 📊 Results

### Performance Table

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| ANN (MLP) | 86.91% | 86.74% | 93.99% | 90.22% |
| **CNN (1-D)** | **97.01%** | **97.88%** | **97.45%** | **97.67%** |
| LSTM (HAM) | 64.24% | 64.24% | 100.00% | 78.23% |
| Transformer | 66.74% | 67.49% | 93.06% | 78.24% |

### 🏆 Best Model — CNN (1-D)

The CNN achieved the highest score across all four metrics. In simple terms:

- Out of every 100 predictions, it got **97 correct**
- When it predicted "Up", it was right **97.9%** of the time (Precision)
- It correctly identified **97.5%** of all actual "Up" movements (Recall)
- Its F1 Score of **0.9767** shows it is well-balanced — not just good at one class

### 📝 Simple Explanation of Metrics

| Metric | What it means in plain English |
|--------|-------------------------------|
| **Accuracy** | Out of all predictions, how many were correct |
| **Precision** | When the model says "Up", how often is it actually Up |
| **Recall** | Out of all actual "Up" cases, how many did the model catch |
| **F1 Score** | A single combined score balancing Precision and Recall |

> **Note:** LSTM achieved 100% Recall — it never missed an "Up" prediction — but its lower Precision means it also incorrectly labelled many "Down" cases as "Up". F1 Score balances both, which is why CNN still wins overall.

---

## 🗂️ Repository Structure

```
├── crypto_ann_models.ipynb   # Main Jupyter notebook (full pipeline)
├── crypto_ann_models.py      # Python script version
├── results_summary.csv       # Final metrics table
├── README.md                 # This file
```

---

## ⚙️ How to Run

**1. Clone the repo**
```bash
git clone https://github.com/your-username/crypto-ann-project.git
cd crypto-ann-project
```

**2. Install dependencies**
```bash
pip install tensorflow scikit-learn pandas numpy matplotlib seaborn
```

**3. Add the dataset**

Download the CSV from [Kaggle](https://www.kaggle.com/datasets/emranalbiek/crypto-quants-dataset/data) and place it in the project folder. Then update this line in the notebook:
```python
CSV_PATH = "your_downloaded_file.csv"
```

**4. Run the notebook**
```bash
jupyter notebook crypto_ann_models.ipynb
```

---

## 🛠️ Libraries & Tools

| Tool | Purpose |
|------|---------|
| TensorFlow / Keras | Building and training neural networks |
| Scikit-learn | Preprocessing, metrics, confusion matrix |
| Pandas / NumPy | Data loading and manipulation |
| Matplotlib / Seaborn | Visualisation and plots |
| Jupyter Notebook | Interactive development environment |

---

*Project submitted as part of the Artificial Neural Networks course.*
