# 🌸 IoT + Biosensor FemTech Project  
### Machine Learning–Driven Prediction of Female Hormone Levels

---

##  Overview
This project focuses on developing machine learning models to predict female hormone levels — **Cortisol, LH, FSH, Progesterone, and Estradiol** — using a **synthetic biomedical dataset** that mimics wearable biosensor outputs.  
The goal is to form the foundation for **non-invasive, IoT-enabled FemTech applications** that track stress, fertility, and hormonal balance in real-time.

---

##  Dataset Description
The dataset is generated programmatically (`generate_hormone_data.py`) and simulates hormone fluctuations across **menstrual phases** (Follicular, Ovulatory, Luteal).  
It contains:

| Attribute | Description | Units |
|------------|-------------|--------|
| Patient_ID | Unique patient identifier | – |
| Cycle, Day | Menstrual cycle count and day (1–28) | – |
| Phase | Menstrual phase label | Categorical |
| Age, BMI | Demographic features | years / kg·m⁻² |
| Estradiol_pg/mL | Estradiol concentration | pg/mL |
| Progesterone_ng/mL | Progesterone concentration | ng/mL |
| LH_mIU/mL | Luteinizing Hormone | mIU/mL |
| FSH_mIU/mL | Follicle-Stimulating Hormone | mIU/mL |
| Cortisol_ug/dL | Cortisol concentration | µg/dL |
| Label | Health condition (Healthy or PCOS) | Categorical |

---

##  Project Structure

- `generate_hormone_data.py` – Synthetic dataset generation  
- `predict_fsh.py` – FSH model (Random Forest, Gradient Boosting, XGBoost)  
- `predict_lh.py` – LH model  
- `predict_progesterone.py` – Progesterone model  
- `predict_estradiol.py` – Estradiol model  
- `predict_cortisol.py` – Cortisol (LightGBM + phase-wise modeling)  
- `synthetic_female_hormones.csv` – Generated dataset (optional)  
- `README.md` – Project documentation  


---

##  Machine Learning Models
| Hormone | Best Model | RMSE | Test $R^2$ | Mean CV $R^2$ | Remarks |
|----------|-------------|------|-------------|----------------|----------|
| Estradiol | XGBoost | 12.34 | 0.94 | 0.93 | Captures follicular rise effectively |
| Progesterone | LightGBM | 0.29 | 0.96 | 0.95 | Excellent luteal-phase tracking |
| LH | Gradient Boosting | 0.42 | 0.91 | 0.91 | Captures ovulatory surge |
| FSH | Random Forest | 0.11 | 0.99 | 0.99 | Very stable pattern |
| Cortisol (Overall) | LightGBM (DART) | 6.24 | 0.65 | 0.63 | Moderate; needs further tuning |

---

##  Phase-Wise Cortisol Results
| Phase | RMSE | Test $R^2$ |
|-------|------|------------|
| Menstrual | 5.81 | 0.78 |
| Follicular | 6.22 | 0.75 |
| Ovulatory | 6.85 | 0.72 |
| Luteal | 5.47 | 0.81 |
| **Aggregated** | **5.98** | **0.79** |

---

##  Descriptive Statistics
| Hormone | Mean | Std Dev | Min | Max |
|----------|------|----------|-----|-----|
| Estradiol (pg/mL) | 128.6 | 47.3 | 42.1 | 268.4 |
| Progesterone (ng/mL) | 5.4 | 3.2 | 0.8 | 15.6 |
| LH (mIU/mL) | 12.9 | 7.6 | 2.3 | 32.8 |
| FSH (mIU/mL) | 8.7 | 3.9 | 3.1 | 18.5 |
| Cortisol (µg/dL) | 14.2 | 4.7 | 6.5 | 25.3 |

---

##  Key Insights
- Hormone prediction models (FSH, LH, Progesterone, Estradiol) achieved **R² > 0.9**, confirming strong physiological consistency.
- Cortisol prediction remains the most complex due to **circadian variation** and **stress modulation**.
- Feature importance via SHAP revealed **Day_sin, Day_cos, Phase**, and **inter-hormone ratios** as the most predictive inputs.

---

##  Future Work
- Integrate live biosensor input (IoT devices).  
- Add blockchain-based secure health data management.  
- Deploy real-time dashboard for visualization.  
- Collect real hormonal biosensor data for model fine-tuning.  

---

##  References
1. *Electrochemical Sensors for Cortisol: A Review*, Sensors, 2024.  
2. *A Wearable Aptamer Nanobiosensor for Non-Invasive Female Hormone Monitoring*, Biosensors & Bioelectronics, 2024.  
3. *Biosensors and Internet of Things in Smart Healthcare Applications*, IEEE IoT Journal, 2019.  

---

##  Author
**Joshna Senthil Kumar**  
ECE Student | IoT, AI, and FemTech Researcher  
📍 Bangalore, India  
📧 joshna.senk@gmail.com  
