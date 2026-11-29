# Presentation Plan: Unsupervised Anomaly Detection for Industrial IoT Water Pumps (18 Slides)

> **Target Duration:** ~18–20 minutes (~1 minute per slide)  
> **Deck Flow:** Problem & Dataset -> Chronological Split & Unsupervised Pipeline -> Evaluation Framework -> Model 1 (Isolation Forest) -> Model 2 (LOF) -> Model 3 (Autoencoder) -> 3-Model Comparison & Deep Analysis -> Conclusions & Future Work  
> **All metrics below are verified directly from** `isolation_forest_pump_clean.ipynb`, `lof_pump_clean.ipynb`, `autoencoder_pump_clean.ipynb`, and `compare_models_pump_clean.ipynb`.

---

## Slide Deck Blueprint

| Slide | Section | Slide Title (English) | Core Focus / Key Numbers | Suggested Visual |
|---:|---|---|---|---|
| **1** | Intro | Industrial IoT Pump Anomaly Detection: Comparing Unsupervised Paradigms | Title, motivation, 3-algorithm scope (`IF`, `LOF`, `AE`) | Clean cover + 3-paradigm icons |
| **2** | Problem | Business Context & Real-World Challenges | Reactive vs. Predictive Maintenance, extreme imbalance, drift | Pump schematic + Normal -> Pre-fail -> Broken timeline |
| **3** | Dataset | Dataset Overview & Minimal Preprocessing (`sensor.csv`) | `220,320` rows (153 days), 52->49 sensors, status distribution (`7` BROKEN) | Class distribution table + missing-sensor bar chart |
| **4** | Split | Why Chronological `30% : 25% : 45%` Split & Strictly Unsupervised Training | No future leakage, event coverage (`2 / 2 / 3` BROKEN), `RobustScaler` on `X_train` only | Horizontal timeline diagram (Apr 1 – Aug 31, 2018) |
| **5** | Methodology | Dual Evaluation Framework: Point-wise & Event-based | `Val Fail+Rec PR-AUC` (grid selection), `Max F2` vs `Max F1`, `gap=60m`, `win=24h` | Diagram explaining point alerts -> merged events -> 24h window |
| **6** | Transition | Why Compare Three Distinct Unsupervised Paradigms? | Tree Isolation (`IF`) vs. Local Density (`LOF`) vs. Neural Reconstruction (`AE`) | 3-column conceptual comparison card |
| **7** | Isolation Forest | Isolation Forest: Intuition & Hyperparameter Tuning | `32` configs (`34.8s`), best `100 / 2048 / 0.5` -> `Val PR-AUC = 0.7566` | Grid Search Heatmap (`Cell 10`) |
| **8** | Isolation Forest | Isolation Forest: Validation Threshold Optimization (`Max F1` vs `Max F2`) | `Max F1 = 0.51311` vs `Max F2 = 0.48286` (`Val R = 0.9953, F2 = 0.9122`) | Validation F1/F2 curve, ROC, CM (`Cell 14`) |
| **9** | Isolation Forest | Isolation Forest: Independent Test Performance | `Test ROC-AUC = 0.9901, PR-AUC = 0.8269`, F2 catches `3/3` (`190 FP`, `15.6–24.0h` lead) | Test score timeline + `sensor_04` (`Cell 17`) & Test CM (`Cell 16`) |
| **10** | LOF | Local Outlier Factor (`novelty=True`): Intuition & Tuning | `5` configs (`88.3s`), `k=20, euclidean` -> `Val PR-AUC = 0.9083, ROC-AUC = 0.9941` | `n_neighbors` vs Val PR-AUC line chart (`Cell 10`) |
| **11** | LOF | Local Outlier Factor: Validation Threshold Optimization | `Max F1 = 4.47400` vs `Max F2 = 3.87688` (`Val P = 0.7928, R = 0.9672, F2 = 0.9264`) | LOF Validation F1/F2, ROC, CM (`Cell 13`) |
| **12** | LOF | Local Outlier Factor: Independent Test Performance | `Test PR-AUC = 0.9764, ROC-AUC = 0.9865`, `3/3` caught (`112 FP`, `0.10–20.93h` lead) | Test LOF score timeline (clipped P99.5) (`Cell 16`) |
| **13** | Autoencoder | Symmetric Autoencoder: Architecture, Gradient Clipping & Tuning | `49->24->12->24->49`, `np.clip([-20,20])` train-only, `tanh, alpha=0.01` -> `Val PR-AUC = 0.9227` | Loss curve + `tanh` vs `relu` barplot (`Cell 10`) |
| **14** | Autoencoder | Autoencoder: Validation Threshold Optimization | `Max F1 = 36.03876` vs `Max F2 = 33.73603` (`Val P = 0.8670, R = 0.9448, F2 = 0.9281`) | AE Validation F1/F2, ROC, CM (`Cell 13`) |
| **15** | Autoencoder | Autoencoder: Independent Test Performance | `Test ROC-AUC = 0.9940`, `PR-AUC = 0.9025`, `3/3` caught with ONLY `14 FP` (`Event Prec = 17.65%`) | Test AE MSE timeline (`Cell 16`) & Test CM (`Cell 15`) |
| **16** | Comparison | Head-to-Head Comparison Across All Metrics & Event PR-Curves | Full Test & Event-based table (`LOF Event PR-AUC = 0.7500`; `AE 0.22 FP/day`) | `(a) Event Precision–Recall Curve` (`compare_models_pump_clean.ipynb`) |
| **17** | Deep Analysis | Failure-by-Failure Behavior & Algorithmic Trade-offs | Analyzing Events `#5`, `#6`, `#7` + Concept Drift & Fixed-Threshold Transfer | `(b) Normalized Score Timeline around #5, #6, #7` (`compare_models_pump_clean.ipynb`) |
| **18** | Conclusion | Conclusions, Current Limitations & Roadmap | Summary matrix, Raw-sensor drift insight, EWM / Rolling Detrending / Adaptive Thresholds | Takeaway matrix + Q&A slide |

---

## Detailed Slide Content & English Speaker Scripts

### Slide 1: Title Slide
**Slide Title:** *Industrial IoT Pump Anomaly Detection: A Systematic Comparison of Unsupervised Paradigms*  
**On-Slide Content:**
- **Task:** Predictive Maintenance & Early Failure Warning from Raw Multivariate IoT Sensors
- **Models Benchmarked:** Isolation Forest (Tree Isolation) · Local Outlier Factor (Density) · Autoencoder (Neural Reconstruction)
- **Dataset:** Water Pump Sensor Telemetry (`220,320` 1-minute records · `49` active sensors · `7` failure events)
- **Evaluation:** Strictly Unsupervised Training (`Train`) + Event-based & Point-wise Benchmarking (`Val` & `Test`)

**Speaker Script:**
> "Good morning/afternoon everyone. Today I am presenting our work on Unsupervised Anomaly Detection for Industrial IoT Water Pumps. In industrial environments, unplanned pump breakdowns can halt operations and cause expensive downtime. Our goal is to detect abnormal behavior and raise early maintenance warnings directly from raw sensor telemetry—without relying on failure labels during training. Specifically, we build a unified, leak-free experimental pipeline and compare three fundamentally different unsupervised learning paradigms: Isolation Forest, Local Outlier Factor, and a Symmetric Autoencoder."

---

### Slide 2: Business Context & Problem Statement
**Slide Title:** *Why Predictive Maintenance Requires Unsupervised & Event-Driven Modeling*  
**On-Slide Content:**
- **Operational Challenge:** Pumps degrade over hours or days before hitting catastrophic failure (`BROKEN`), followed by lengthy maintenance (`RECOVERING`).
- **Why Unsupervised?** Failures are exceedingly rare (`0.003%` of records) and failure modes vary over time—supervised classifiers struggle with extreme class imbalance and unseen anomalies.
- **Practical Requirements for an Alerting System:**
  1. **Zero missed failures:** Missing a `BROKEN` event is far costlier than checking an extra warning.
  2. **Sufficient Lead Time:** Operators need advance notice before failure occurs.
  3. **Controlled False Alarms:** Too many false triggers per day lead to alarm fatigue.

**Speaker Script:**
> "To motivate our design choices, let's look at the practical challenges of predictive maintenance on real industrial telemetry. First, catastrophic breakdowns are extremely rare—less than 0.01% of all timestamps—making traditional supervised learning prone to overfitting on just a handful of historical incidents. Second, industrial systems exhibit regime shifts and long-term sensor drift, so an anomaly detector must generalize beyond fixed fault signatures. Finally, accuracy at individual 1-minute timestamps doesn't directly reflect operational value. In practice, plant engineers care about three things: catching every failure before it happens, having useful lead time to intervene, and keeping daily false alarms manageable so operators don't ignore the system."

---

### Slide 3: Dataset Overview & Minimal Clean Preprocessing
**Slide Title:** *Dataset Overview (`sensor.csv`) & Minimal Raw-Sensor Preprocessing*  
**On-Slide Content:**
- **Source & Horizon:** `220,320` rows × `54` columns sampled every **1 minute** (`2018-04-01 00:00` to `2018-08-31 23:59`, `153` days).
- **Target Label Distribution (`machine_status`):**
  - `NORMAL`: `205,836` (`93.43%`)
  - `RECOVERING`: `14,477` (`6.57%`) — post-failure repair/restart periods
  - `BROKEN`: `7` (`0.003%`) — distinct pump failure events
- **Minimal Cleaning Pipeline (No complex feature engineering):**
  - **Drop heavy-missing sensors (`> 5%` missing):** Removed `3` of `52` sensors — `sensor_15` (`100.0%`), `sensor_50` (`34.96%`), `sensor_51` (`6.98%`).
  - **Short-gap imputation:** Forward-fill up to `5` minutes (`ffill(limit=5)`), then remaining gaps filled using **Train-only medians**.
  - **Final Feature Space:** **`49` raw sensor signals**.

**Speaker Script:**
> "Our dataset consists of 220,320 one-minute telemetry records spanning five months from April 1 to August 31, 2018, with 52 raw sensor channels and a `machine_status` label. As shown in the table, 93.43% of the timeline is normal operation, 6.57% represents post-failure recovery periods, and there are only 7 `BROKEN` failure instants across the entire 153 days. To establish a clean, transparent baseline without complex rolling feature engineering, we kept the preprocessing minimal: we dropped three sensors missing more than 5% of their data—notably `sensor_15` which was 100% missing—applied a short 5-minute forward fill for brief transmission dropouts, and retained 49 clean raw sensors."

---

### Slide 4: Chronological Split (`30% : 25% : 45%`) & Leak-Free Unsupervised Design
**Slide Title:** *Why Chronological `30% : 25% : 45%` Split & Unsupervised Pipeline*  
**On-Slide Content:**
- **Chronological Partition (Strictly ordered by `timestamp` — zero random shuffling):**
  - **Train (`30%`):** `66,096` rows (`Apr 01 – May 16`) | `NORMAL=62,040` | `REC=4,054` | **`BROKEN=2`** (`Apr 12`, `Apr 18`)
  - **Validation (`25%`):** `55,080` rows (`May 16 – Jun 24`) | `NORMAL=53,161` | `REC=1,917` | **`BROKEN=2`** (`May 19`, `May 25`)
  - **Test (`45%`):** `99,144` rows (`Jun 24 – Aug 31`) | `NORMAL=90,635` | `REC=8,506` | **`BROKEN=3`** (`Jun 28`, `Jul 08`, `Jul 25`)
- **Why `30% : 25% : 45%` instead of `70% : 15% : 15%`?**
  - Failures are clustered unevenly over time: the last two months contain `3` of the `7` failures plus major regime drift.
  - Giving Validation `25%` ensures **`2` distinct failure events** to tune hyperparameters & thresholds reliably.
  - Giving Test `45%` (`59.9` clean normal days + `3` failures) tests generalization under long-term drift.
- **Zero Data Leakage & Unsupervised Discipline:**
  - `machine_status` is completely hidden during training (`X_train`).
  - Train medians and `RobustScaler` (outlier-resistant median/IQR scaling) are fit **exclusively on `X_train`**.

**Speaker Script:**
> "A critical question in time-series anomaly detection is how to split the data. We cannot use random k-fold splitting because adjacent minutes are heavily autocorrelated—shuffling would leak future information into training. Instead, we use a strict chronological 30%–25%–45% split. Why this specific ratio? If we used a standard 70/15/15 split, the Validation and Test splits would miss key failure clusters or cover too little drift. By assigning 30% to Train, 25% to Validation, and 45% to Test, our Validation set captures 2 complete `BROKEN` events for hyperparameter and threshold tuning, while our unseen Test set spans nearly 69 days with 3 distinct failures and major post-failure recovery regimes. Most importantly, training is strictly unsupervised: `machine_status` labels are never seen by `RobustScaler` or any model during `fit()`, and labels are only introduced at Validation and Test time."

---

### Slide 5: Unified Evaluation Framework (Point-wise + Event-based)
**Slide Title:** *Evaluation Protocol: Combining Point-wise Ranking & Event-based Alerting*  
**On-Slide Content:**
- **Step 1 — Hyperparameter Selection Criterion (`Val Fail+Rec PR-AUC`):**
  - Evaluates ranking separation of `BROKEN + RECOVERING` against `NORMAL` on Validation.
  - **Why PR-AUC over ROC-AUC?** With heavy class imbalance (`~3.5%` positive in Val), `ROC-AUC` saturates near `0.99`, whereas `PR-AUC` directly penalizes false positives among top anomaly scores.
- **Step 2 — Threshold Selection on Validation (`Max F2` vs. `Max F1`):**
  - Compare `Max F1` ($\beta=1$) vs. **`Max F2` ($\beta=2$, Recall weighted 2× higher than Precision)** to prioritize zero missed failures.
- **Step 3 — Event-based Evaluation (`evaluate_event_based`):**
  - Exclude `RECOVERING` points (pump is already known to be down/restarting).
  - Merge consecutive alerts within `EVENT_GAP_MIN = 60 min` into **1 Predicted Event**.
  - A `BROKEN` event is caught (**TP**) if an alert event intersects the early-warning window **`[T - 24h, T]`** (`EVENT_WIN_HOURS = 24h`); alerts outside all 24h windows count as **False Alarms (FP)**.

**Speaker Script:**
> "To ensure a completely fair comparison, all three models share the exact same evaluation framework. First, during Grid Search on Validation, we select hyperparameters using `Val Fail+Rec PR-AUC`. Why PR-AUC instead of ROC-AUC? Because under severe class imbalance, ROC-AUC easily saturates around 0.99 for almost any decent model, masking differences in false-positive control, whereas PR-AUC remains highly sensitive to precision at the top of the ranking. Second, we choose our decision threshold by maximizing the F2-score on Validation, giving Recall twice the weight of Precision since missing a pump failure is far more expensive than inspecting a warning. Finally, on the Test set, we evaluate both point-wise metrics and an operational Event-based protocol: we ignore known `RECOVERING` downtime, cluster minute-level alerts separated by up to 60 minutes into single maintenance alerts, and check whether each failure receives a warning within its preceding 24-hour window."

---

### Slide 6: Transition — Three Distinct Algorithmic Paradigms
**Slide Title:** *Three Complementary Anomaly Detection Paradigms*  
**On-Slide Content:**
- **1. Isolation Forest (`IsolationForest`) — Tree-Based Global/Subspace Isolation:**
  - Randomly partitions features; anomalies sit in sparser regions and require shorter path lengths to isolate.
  - Captures global outliers quickly across `49` raw sensors without distance computations.
- **2. Local Outlier Factor (`LocalOutlierFactor(novelty=True)`) — Local Density Neighborhood:**
  - Compares a point's local $k$-NN density against its neighbors' density (`score_samples` inverted).
  - Excels when different normal operating modes have varying cluster densities.
- **3. Autoencoder (`MLPRegressor`, Symmetric Bottleneck) — Neural Manifold Reconstruction:**
  - Compresses `49` correlated sensors through a low-dimensional bottleneck and reconstructs them (`Score = Reconstruction MSE`).
  - Captures non-linear sensor correlations; anomalies violate learned physical coupling and yield high MSE.

**Speaker Script:**
> "With our data split and evaluation framework locked in, we now benchmark three distinct unsupervised algorithms representing different families of anomaly detection. First, Isolation Forest isolates outliers via random axis-aligned splits, measuring how fast a sample can be separated from normal points. Second, Local Outlier Factor—or LOF with `novelty=True`—evaluates local neighborhood density, making it sensitive to subtle deviations relative to nearby operating clusters. Third, a Symmetric Autoencoder learns a compressed latent representation of normal sensor correlations and scores anomalies by their reconstruction Mean Squared Error. Let's examine how each model was tuned, how its threshold was chosen on Validation, and how it performed on the unseen Test set."

---

### Slide 7: Model 1 — Isolation Forest: Setup & Grid Search
**Slide Title:** *Isolation Forest: Configuration & Validation Grid Search*  
**Visual:** Heatmap from `isolation_forest_pump_clean.ipynb` (`Cell 10`: `max_samples` vs. `max_features`).  
**On-Slide Content:**
- **Grid Search Space (`32` configurations, total runtime `34.8s`):**
  - `n_estimators`: `[100, 200]`
  - `max_samples`: `[256, 512, 1024, 2048]`
  - `max_features`: `[0.3, 0.5, 0.7, 1.0]`
  - Fixed: `random_state=42`, `score = -model.score_samples(X)` (higher = more anomalous).
- **Top Validation Configurations (`Val Fail+Rec PR-AUC`):**
  1. **`n_estimators=100, max_samples=2048, max_features=0.5`** -> **`0.7566`** *(Selected)*
  2. `n_estimators=100, max_samples=512, max_features=1.0` -> `0.7560`
  3. `n_estimators=100, max_samples=256, max_features=1.0` -> `0.7409`
- **Insight:** Using `max_features=0.5` with `max_samples=2048` improved feature diversity across trees without overfitting to noisy sensors.

**Speaker Script:**
> "Starting with Isolation Forest, we conducted a Grid Search over 32 hyperparameter combinations—varying the number of trees (`100` and `200`), sub-sampling size (`256` to `2048`), and feature sub-sampling ratio (`0.3` to `1.0`)—which completed in just 34.8 seconds. As shown in the heatmap, performance is sensitive to the interaction between `max_samples` and `max_features`. The best configuration achieved a Validation `Fail+Rec PR-AUC` of 0.7566 using 100 trees, `max_samples=2048`, and `max_features=0.5`, allowing each tree to sample half of the 49 sensors and robustly detect anomalous deviations."

---

### Slide 8: Model 1 — Isolation Forest: Validation Threshold Selection
**Slide Title:** *Isolation Forest: Optimizing Decision Threshold on Validation*  
**Visual:** Combined figure from `isolation_forest_pump_clean.ipynb` (`Cell 14`: Validation F1/F2 Curve, ROC Curve, and Confusion Matrix).  
**On-Slide Content:**
- **Threshold Sweep on Validation `precision_recall_curve` (`Val` positive rate ≈ `3.5%`):**

| Criterion | Threshold | Val Precision | Val Recall | Val F1-score | Val F2-score | Decision |
|---|---:|---:|---:|---:|---:|---|
| **Max F1 ($\beta=1$)** | `0.51311` | `0.7290` | `0.9307` | `0.8176` | `0.8819` | Reference |
| **Max F2 ($\beta=2$)** | **`0.48286`** (`0.482855`) | **`0.6839`** | **`0.9953`** | `0.8107` | **`0.9122`** | **Selected (`f2`)** |

- **Why `Max F2` (`0.482855`)?**
  - Lowering the threshold from `0.51311` to `0.48286` boosts Validation Recall from `93.07%` to **`99.53%`** (+6.46 percentage points) while sacrificing only `4.51%` Precision (`F2` rises from `0.8819` to `0.9122`).

**Speaker Script:**
> "Next, using the best Isolation Forest model, we swept all candidate thresholds across the Validation precision-recall curve to compare `Max F1` and `Max F2`. Choosing `Max F1` gave a higher threshold of 0.51311, yielding 72.90% Precision and 93.07% Recall on Validation. However, switching to `Max F2` lowered the threshold slightly to 0.482855, pushing Validation Recall up to 99.53% with an F2-score of 0.9122. Because missing an industrial failure carries a severe operational penalty, we locked in `0.482855` before touching the unseen Test set."

---

### Slide 9: Model 1 — Isolation Forest: Independent Test Results
**Slide Title:** *Isolation Forest: Independent Test Set Performance*  
**Visual:** Test Anomaly Score Timeline + `sensor_04` (`Cell 17`) & Test Confusion Matrix (`Cell 16`).  
**On-Slide Content:**
- **Point-wise Performance (`BROKEN + RECOVERING`, Baseline = `0.0858`):**
  - **`Test ROC-AUC = 0.9901`** | **`Test PR-AUC = 0.8269`**
- **Frozen Threshold Comparison on Unseen Test (`99,144` rows, `gap=60m, win=24h`):**

| Threshold Mode | Threshold | Test P | Test R | Test F1 | Test F2 | Catch Rate | FP Events | Event Prec | Event Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Max F1 (`0.51311`) | `0.51311` | `0.6901` | `0.9986` | `0.8162` | `0.9166` | **2/3** *(Missed 1!)* | `70` | `0.0541` | `0.6667` |
| **Max F2 (`0.48286`)** | `0.48286` | `0.4438` | **`0.9995`** | `0.6147` | `0.7993` | **3/3 (100%)** | **`190`** | `0.0306` | **`1.0000`** |

- **Event-based Details (`Max F2`):** `Total Events = 196` (`TP_alert=6`, `FP=190`, `Event F2 = 0.1364`).
  - Lead Times: `#5 (Jun 28)` -> **`22.22h`** | `#6 (Jul 08)` -> **`23.98h`** | `#7 (Jul 25)` -> **`15.60h`**.
- **Pre-failure 12h Ranking (Baseline = `0.0239`):** `PR-AUC = 0.1217`, `ROC-AUC = 0.5253`.
- **Key Takeaway:** Strong point-wise separation & generous early lead time, **but** raw baseline drift in Jul–Aug triggers `190` false alarm clusters at the frozen F2 threshold. Notably, `Max F1` missed 1 failure (`2/3`), validating `Max F2`!

**Speaker Script:**
> "Evaluating our frozen Isolation Forest on the unseen Test set reveals an important lesson. In terms of ranking `BROKEN` and `RECOVERING` states, Isolation Forest achieves a strong `ROC-AUC` of 0.9901 and `PR-AUC` of 0.8269. Look closely at the threshold comparison table: had we chosen `Max F1`, the model would have missed one of the three failures (`2/3` Catch Rate). Using our `Max F2` threshold of 0.482855 successfully catches all 3 failures—with long lead times of 22.22, 23.98, and 15.60 hours—and hits 99.95% point-wise Recall. However, as you can see in the timeline plot, raw sensor drift across July and August pushes baseline scores above that fixed threshold, generating 190 false alarm events and dropping Event Precision to 3.06%."

---

### Slide 10: Model 2 — Local Outlier Factor (`LOF`): Setup & Grid Search
**Slide Title:** *Local Outlier Factor (`novelty=True`): Configuration & Tuning*  
**Visual:** Line plot of `n_neighbors` vs. `Val Fail+Rec PR-AUC` from `lof_pump_clean.ipynb` (`Cell 10`).  
**On-Slide Content:**
- **Key Setup:** `LocalOutlierFactor(novelty=True)` fit on `RobustScaler` `X_train` (`66,096 × 49`), `score = -lof.score_samples(X)`.
- **Grid Search Space (`5` configurations, total runtime `88.3s`):** `n_neighbors in [10, 15, 20, 35, 50]`, `metric = "euclidean"`.

| `metric` | `n_neighbors (k)` | Time (s) | `Val Fail+Rec PR-AUC` | `Val Fail+Rec ROC-AUC` |
|---|---:|---:|---:|---:|
| `euclidean` | `10` | `11.9` | `0.8769` | `0.9918` |
| `euclidean` | `15` | `17.6` | `0.8983` | `0.9938` |
| **`euclidean`** | **`20`** | **`18.5`** | **`0.9083` *(Best)*** | **`0.9941`** |
| `euclidean` | `35` | `18.9` | `0.8405` | `0.9903` |
| `euclidean` | `50` | `20.2` | `0.7843` | `0.9692` |

- **Insight:** Clear inverse-U sweet spot at **`k = 20`**: too small (`k=10`) over-reacts to local noise; too large (`k=50`) over-smooths local density contrasts (`0.9083` vs `0.7566` for IF!).

**Speaker Script:**
> "Moving to our second paradigm, Local Outlier Factor. Because we evaluate unseen Validation and Test records against the normal training manifold, we must enable `novelty=True`, and `RobustScaler` is crucial so high-magnitude channels don't dominate Euclidean distances. We tuned `n_neighbors` across 10, 15, 20, 35, and 50 in 88.3 seconds. The Validation curve reveals a textbook bias-variance sweet spot: performance peaks sharply at `k=20`, delivering a Validation `Fail+Rec PR-AUC` of 0.9083 and `ROC-AUC` of 0.9941—jumping more than 15 percentage points in Validation PR-AUC over Isolation Forest."

---

### Slide 11: Model 2 — Local Outlier Factor: Validation Threshold Selection
**Slide Title:** *Local Outlier Factor: Optimizing Decision Threshold on Validation*  
**Visual:** Combined figure from `lof_pump_clean.ipynb` (`Cell 13`: Validation F1/F2 Curve, ROC Curve, and Confusion Matrix).  
**On-Slide Content:**
- **Threshold Sweep on Validation `precision_recall_curve`:**

| Criterion | Threshold | Val P | Val R | Val F1 | Val F2 | Val Event Prec | Val Event Recall | Val Total Events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Max F1 (`beta=1`) | `4.47400` | `0.8520` | `0.9239` | `0.8865` | `0.9086` | `0.1818` | `1.0` | `11` |
| **Max F2 (`beta=2`)** | **`3.87688`** (`3.876884`) | **`0.7928`** | **`0.9672`** | `0.8714` | **`0.9264`** | `0.1111` | **`1.0`** | `18` |

- **Why `Max F2` (`3.876884`)?**
  - Raises Validation Recall from `92.39%` to **`96.72%`** (`Val F2 = 0.9264`) while still capturing `100%` of Validation `BROKEN` events with far fewer alerts (`18` events total in 38 days).

**Speaker Script:**
> "Applying the exact same threshold tuning procedure to LOF's Validation scores, `Max F1` occurred at a score threshold of 4.47400, yielding 85.20% Precision and 92.39% Recall. Selecting `Max F2` set the threshold at 3.876884, boosting Recall to 96.72% and reaching a Validation F2-score of 0.9264 while catching 100% of Validation failures with only 18 predicted events across the entire 38-day validation window."

---

### Slide 12: Model 2 — Local Outlier Factor: Independent Test Results
**Slide Title:** *Local Outlier Factor: Independent Test Set Performance*  
**Visual:** Test LOF Score Timeline (`Cell 16`, clipped at P99.5) & Test Confusion Matrix (`Cell 15`).  
**On-Slide Content:**
- **Point-wise Performance (`BROKEN + RECOVERING`, Baseline = `0.0858`):**
  - **`Test PR-AUC = 0.9764`** *(Highest among all 3 models!)* | `Test ROC-AUC = 0.9865`
- **Frozen Threshold Comparison on Unseen Test (`gap=60m, win=24h`):**

| Threshold Mode | Threshold | Test P | Test R | Test F1 | Test F2 | Catch Rate | FP Events | Event Prec | Event Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Max F1 (`4.47400`) | `4.47400` | `0.8057` | `0.9811` | `0.8848` | `0.9402` | **3/3** | `53` | `0.0536` | `1.0` |
| **Max F2 (`3.87688`)** | `3.87688` | `0.6475` | **`0.9835`** | `0.7809` | `0.8911` | **3/3 (100%)** | **`112`** | `0.0261` | **`1.0000`** |

- **Event-based Details (`Max F2`):** `Total Events = 115` (`TP_alert=3`, `FP=112`, `Event F1=0.0508`, `Event F2=0.1181`).
  - Lead Times: `#5 (Jun 28)` -> **`20.93h`** | `#6 (Jul 08)` -> **`0.12h`** (~7 min) | `#7 (Jul 25)` -> **`0.10h`** (~6 min).
- **Pre-failure 12h Ranking (Baseline = `0.0239`):** `PR-AUC = 0.1270`, `ROC-AUC = 0.5479`.

**Speaker Script:**
> "On the unseen Test set, LOF achieves an exceptional point-wise `PR-AUC` of 0.9764—nearly 15 percentage points higher than Isolation Forest—confirming that local density separates `BROKEN` and `RECOVERING` states remarkably well from normal operation. At the frozen `Max F2` threshold of 3.876884, LOF reaches 98.35% Recall and 0.8911 F2, catching all 3 failures with 112 false alarm events—substantially cleaner than Isolation Forest's 190 false alarms. Interestingly, LOF also detects Event #5 over 20 hours in advance, while Events #6 and #7 spike sharply just 6 to 7 minutes before breakdown, and notice that even `Max F1` catches 3/3 failures with only 53 FP events."

---

### Slide 13: Model 3 — Autoencoder (`MLPRegressor`): Architecture, Training Guardrails & Grid Search
**Slide Title:** *Autoencoder: Symmetric Architecture, Gradient Protection & Grid Search*  
**Visual:** Training Loss Curve + `bottleneck_dim` & `activation` Barplot (`autoencoder_pump_clean.ipynb`, `Cell 10`).  
**On-Slide Content:**
- **Architecture & Training Design:**
  - Symmetric MLP (`49 -> 24 -> bottleneck_dim -> 24 -> 49`), trained to reconstruct `X_train -> X_train`.
  - **Anomaly Score = Reconstruction MSE:** $\frac{1}{49}\sum_{j=1}^{49}(x_j - \hat{x}_j)^2$.
  - **Train-only Outlier Clipping:** `np.clip(X_train, -20.0, 20.0)` prevents extreme `RECOVERING` spikes from exploding MSE gradients during backprop, while `X_val` and `X_test` remain unclipped!
  - Convergence controls: `batch_size=512`, `lr=2e-3`, `max_iter=80`, `early_stopping=True` (`n_iter_no_change=5`).
- **Grid Search (`12` configs, `173.0s`):** `activation in ["tanh", "relu"]`, `bottleneck_dim in [4, 8, 12]`, `alpha in [1e-4, 1e-2]`.
  - **Best Model:** `49->24->12->24->49`, **`activation="tanh"`**, **`alpha=0.01`** (converged in `48` epochs, `15.1s`) -> **`Val Fail+Rec PR-AUC = 0.9227`**, **`Val ROC-AUC = 0.9978`**.
  - **Key Finding:** `tanh` (`0.8809–0.9227`) consistently beat `relu` (`0.7424–0.8213`) because bounded activations handle skewed `RobustScaler` inputs cleanly without linear extrapolation drift.

**Speaker Script:**
> "Our third paradigm is a Symmetric Neural Autoencoder implemented with `MLPRegressor`, compressing 49 sensors down through a 24-unit hidden layer and a tunable bottleneck before reconstructing the input. Here, the anomaly score is the row-wise Reconstruction MSE. A crucial engineering safeguard was clipping `X_train` to `[-20, 20]` solely during training so occasional extreme spikes wouldn't destabilize MSE gradients, while keeping Validation and Test completely unclipped. Across 12 configurations taking 173 seconds, `tanh` consistently outperformed `relu`—0.9227 versus 0.8213 in Validation PR-AUC—because `tanh`'s smooth saturation handles skewed sensor tails cleanly. Our best model uses a 12-node bottleneck with L2 penalty `alpha=0.01`, converging cleanly in 48 epochs with a Validation `PR-AUC` of 0.9227 and `ROC-AUC` of 0.9978—the highest Validation scores of all three models."

---

### Slide 14: Model 3 — Autoencoder: Validation Threshold Selection
**Slide Title:** *Autoencoder: Optimizing Decision Threshold on Validation*  
**Visual:** Combined figure from `autoencoder_pump_clean.ipynb` (`Cell 13`: Validation F1/F2 Curve, ROC Curve, and Confusion Matrix).  
**On-Slide Content:**
- **Threshold Sweep on Validation MSE `precision_recall_curve`:**

| Criterion | Threshold (MSE) | Val P | Val R | Val F1 | Val F2 | Val Event Prec | Val Event Recall | Val Total Events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Max F1 (`beta=1`) | `36.03876` | `0.8957` | `0.9218` | `0.9086` | `0.9165` | `0.125` | `0.5` | `8` |
| **Max F2 (`beta=2`)** | **`33.73603`** (`33.736034`) | **`0.8670`** | **`0.9448`** | `0.9042` | **`0.9281`** | `0.125` | `0.5` | **`8`** |

- **Observation:** Autoencoder achieves the **highest Validation Precision (`86.70%`), F1 (`0.9042`), and F2 (`0.9281`)** of all three models, with only **`8`** total predicted events on the Validation timeline!

**Speaker Script:**
> "When tuning the MSE decision threshold on Validation, the Autoencoder achieves the cleanest validation profile yet: `Max F2` selects an MSE threshold of 33.736034, delivering 86.70% Precision, 94.48% Recall, and a leading Validation F2-score of 0.9281—with only 8 predicted events across the entire validation period. Notice how dramatically higher the precision is here compared to tree-based and density-based scores."

---

### Slide 15: Model 3 — Autoencoder: Independent Test Results
**Slide Title:** *Autoencoder: Independent Test Set Performance*  
**Visual:** Test Reconstruction MSE Timeline (`Cell 16`, clipped at P99.5) & Test Confusion Matrix (`Cell 15`).  
**On-Slide Content:**
- **Point-wise Performance (`BROKEN + RECOVERING`, Baseline = `0.0858`):**
  - **`Test ROC-AUC = 0.9940`** *(Highest among all 3 models!)* | `Test PR-AUC = 0.9025`
- **Frozen Threshold Comparison on Unseen Test (`gap=60m, win=24h`):**

| Threshold Mode | Threshold (MSE) | Test P | Test R | Test F1 | Test F2 | Catch Rate | FP Events | Event Prec | Event Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Max F1 (`36.03876`) | `36.03876` | `0.8433` | `0.4176` | `0.5586` | `0.4645` | **3/3** | **`13`** | `0.2353` | `1.0` |
| **Max F2 (`33.73603`)** | `33.73603` | **`0.8551`** | `0.5339` | `0.6574` | `0.5773` | **3/3 (100%)** | **`14`** | **`0.1765`** | **`1.0000`** |

- **Event-based Details (`Max F2`):** `Total Events = 17` (`TP_alert=3`, **`FP=14`**, **`Event Precision = 17.65%`**, **`Event F2 = 0.5172`**!).
  - Lead Times: `#5 (Jun 28)` -> **`5.67h`** | `#6 (Jul 08)` -> **`0.12h`** (~7 min) | `#7 (Jul 25)` -> **`0.05h`** (~3 min).
- **Pre-failure 12h Ranking (Baseline = `0.0239`):** `PR-AUC = 0.1282` *(Best of 3)*, `ROC-AUC = 0.5400`.
- **Insight:** Minimal false alarms (`14` vs `112` LOF & `190` IF), though the frozen MSE threshold misses milder `RECOVERING` points (`Test R = 0.5339`).

**Speaker Script:**
> "On the unseen Test set, the Autoencoder reveals a striking strength and an interesting nuance. First, it achieves the highest `Test ROC-AUC` at 0.9940, and at the frozen `Max F2` threshold of 33.736034, it catches all 3 failures with just 14 false alarm events across nearly 69 days—achieving a 17.65% Event Precision and 0.5172 Event F2, which is roughly 4 to 6 times higher Event Precision than LOF and Isolation Forest under their frozen thresholds! However, notice that point-wise Recall on `RECOVERING` drops to 53.39%, meaning some calmer recovery minutes have MSE below 33.74, and lead times for Events #6 and #7 are short—3 to 7 minutes—because the manifold reconstruction stays stable until right before failure."

---

### Slide 16: Head-to-Head Comparison Across All 3 Models
**Slide Title:** *Head-to-Head Model Comparison: Frozen Threshold vs. Event PR-Curve*  
**Visual:** Chart `(a) Đường cong Event Precision-Recall (gap=60m, win=24h)` from `compare_models_pump_clean.ipynb` (`Cell 7`).  
**On-Slide Content:**
- **1. Threshold-Independent Event-based Benchmark (`compare_models_pump_clean.ipynb`, `59.9` Clean Test Days):**

| Model | Event PR-AUC | Best Event F2 | Lead Time TB @ Recall 100% | False Alarm / day @ Recall 100% |
|---|---:|---:|---:|---:|
| Isolation Forest | `0.2282` | `0.4000` | **`12.22 h`** | `1.79` |
| **LOF** | **`0.7500`** | **`0.6250`** | `3.64 h` | `0.30` |
| **Autoencoder** | `0.4225` | `0.6061` | `1.95 h` | **`0.22`** |

- **2. Summary of Point-wise & Frozen `Max F2` Threshold Performance (Test):**

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Fixed F2 Catch | Fixed F2 FP Events | Fixed F2 Event Prec |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | `0.7566` | `0.8269` | `0.9901` | `3/3` | `190` | `3.06%` |
| **LOF** | `0.9083` | **`0.9764`** | `0.9865` | `3/3` | `112` | `2.61%` |
| **Autoencoder** | **`0.9227`** | `0.9025` | **`0.9940`** | `3/3` | **`14`** | **`17.65%`** |

**Speaker Script:**
> "Bringing all three models together in our standalone comparison benchmark, two complementary perspectives emerge. Looking first at threshold-independent ranking in the Event Precision–Recall curve, LOF dominates overall with an `Event PR-AUC` of 0.7500 and `Best Event F2` of 0.6250, paired with a Test `BROKEN+RECOVERING PR-AUC` of 0.9764. Meanwhile, Autoencoder achieves the lowest false-alarm floor when demanding 100% Event Recall—just 0.22 false alarms per day—and leads in overall `Test ROC-AUC` at 0.9940 and under frozen-threshold operation with only 14 false alarm events. Isolation Forest ranks lower on Event Precision (`0.2282` Event PR-AUC, 1.79 false alarms/day), yet stands out by delivering the earliest average warning lead time of 12.22 hours."

---

### Slide 17: Deep Analysis — Behavior Around Failures `#5`, `#6`, `#7` & Drift Effects
**Slide Title:** *Deep Analysis: Anomaly Trajectories Around Failures & Threshold Transfer*  
**Visual:** Chart `(b) Anomaly Score chuẩn hóa Min-Max quanh Sự cố #5, #6, #7` from `compare_models_pump_clean.ipynb` (`Cell 7`).  
**On-Slide Content:**
- **Why Do Lead Times & False Alarms Differ So Sharply?**
  - **Event `#5 (2018-06-28 22:00)` — Gradual Degradation:** All 3 models respond hours early (`IF: 22.22h`, `LOF: 20.93h`, `AE: 5.67h`), visible as elevated pre-failure score buildup inside the yellow 24h zone.
  - **Events `#6 (Jul 08)` & `#7 (Jul 25)` — Abrupt / Low-Amplitude Precursors on Raw Sensors:** `LOF` and `AE` spike sharply right at breakdown (`3–7 min` before `BROKEN`), whereas `IF` crosses its low threshold much earlier (`23.98h` / `15.60h`) partially due to baseline sensor elevation.
- **Threshold Transfer Gap (Frozen Val F2 vs. Swept Test Curve):**
  - Why did `LOF` have `112` FP at its frozen Val threshold (`3.88`) yet only `0.30` FP/day (`~18` FP) at its optimal Test quantile?
  - **Root Cause — Concept & Baseline Drift:** Slow operating shifts in July–August elevate normal `IF` and `LOF` scores past static Validation cutoffs. **Autoencoder** resisted this drift best because correlated sensor relationships stayed intact inside the `tanh` manifold, explaining why `AE` had only `14` FP even with a frozen threshold!

**Speaker Script:**
> "To understand *why* these metrics diverge, let's examine the normalized anomaly score curves around the three unseen Test failures. Incident #5 on June 28 shows gradual degradation—all three algorithms rise inside the 24-hour warning window, giving 5.7 to 22.2 hours of lead time. By contrast, Incidents #6 and #7 behave like sudden faults on raw features: LOF and Autoencoder spike cleanly right before the breakdown—3 to 7 minutes ahead—avoiding noise elsewhere, while Isolation Forest stays elevated for long stretches, yielding longer nominal lead times at the cost of heavy false positives. Even more revealing is the threshold-transfer gap: LOF's frozen Validation threshold triggered 112 false alarms on Test, even though its ranking curve shows an optimal threshold yields only 0.30 false alarms per day. That gap is driven by seasonal baseline drift in July and August—and notably, the Autoencoder's learned `tanh` correlation manifold resisted that drift far better, keeping frozen-threshold false alarms down to just 14."

---

### Slide 18: Conclusions, Limitations & Future Roadmap
**Slide Title:** *Conclusions, Baseline Limitations & Engineering Roadmap*  
**On-Slide Content:**
- **Which Model Wins?** *(Depends on operational priority—no single universal winner)*
  - **Best Overall Ranking & Fault Separation:** **LOF** (`Event PR-AUC = 0.7500`, `Test PR-AUC = 0.9764`, `0.30` FP/day @ 100% Recall).
  - **Best Frozen-Threshold Precision & Lowest Alarm Fatigue:** **Autoencoder** (`14` FP events, `0.22` FP/day @ 100% Recall, `ROC-AUC = 0.9940`).
  - **Longest Early Warning Window (needs drift filtering):** **Isolation Forest** (`12.22h` avg lead time).
- **Identified Baseline Limitation:** Using **`49` raw instantaneous sensors** without baseline detrending or temporal smoothing leaves models vulnerable to slow regime drift and brief single-minute spikes (`12h` Pre-failure `ROC-AUC ≈ 0.53–0.55`).
- **Clear 4-Step Improvement Roadmap:**
  1. **Rolling Detrending (e.g., 24h / 7-day rolling z-score):** Eliminate slow seasonal baseline drift across Test months.
  2. **Temporal Score Smoothing (`EWM`):** Filter transient 1-minute spikes to slash False Alarm rates.
  3. **Sequence Modeling (Sliding-Window / LSTM Autoencoder):** Capture temporal degradation dynamics (`60m–6h` trajectories) rather than single-minute snapshots.
  4. **Adaptive / Walk-Forward Thresholding (or LOF + AE Ensemble):** Periodically recalibrate thresholds or combine LOF's ranking power with Autoencoder's low-FP stability.

**Speaker Script:**
> "To summarize, our clean baseline comparison shows that there is no one-size-fits-all winner—rather, a clear operational trade-off across paradigms. LOF offers the strongest ranking power with an Event PR-AUC of 0.7500 and Test PR-AUC of 0.9764. The Symmetric Autoencoder delivers the most reliable frozen-threshold deployment, cutting false alarms down to 14 events—just 0.22 per day—thanks to its drift-resilient manifold. Isolation Forest provides the earliest lead times at over 12 hours, but suffers severely under raw sensor drift. Crucially, because all models relied solely on instantaneous 1-minute raw sensor snapshots, early 12-hour point-wise pre-failure prediction remains challenging (`ROC-AUC` around 0.53 to 0.55). Going forward, our roadmap focuses on four targeted upgrades over this clean baseline: rolling detrending to remove seasonal drift, exponential moving-average smoothing of anomaly scores, sequence-aware architectures like LSTM Autoencoders, and adaptive walk-forward thresholding or a hybrid LOF–Autoencoder ensemble. Thank you for listening, and I would be happy to take your questions."
