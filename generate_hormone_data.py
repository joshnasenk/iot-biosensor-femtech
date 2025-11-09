import numpy as np
import pandas as pd
import random

# ------------------------------
# Parameters
# ------------------------------
num_patients = 300
cycles_per_patient = 3
days_per_cycle = 28

# Hormone ranges (approximate normal values)
ranges = {
    "Estradiol": (30, 400),       # pg/mL
    "Progesterone": (0.1, 20),    # ng/mL
    "LH": (1, 25),                # mIU/mL
    "FSH": (3, 12),               # mIU/mL
    "Cortisol": (6, 23),          # µg/dL
}

# ------------------------------
# Helper functions
# ------------------------------
def generate_hormone_curve(day, hormone, label):
    """Generate synthetic hormone values depending on cycle phase + PCOS or Healthy"""
    if hormone == "Estradiol":
        if day < 14:  # follicular rise
            value = np.interp(day, [1, 13], [ranges[hormone][0], ranges[hormone][1]])
        elif day == 14:  # ovulatory peak
            value = ranges[hormone][1] + np.random.normal(0, 20)
        else:  # luteal decline
            value = np.interp(day, [15, 28], [ranges[hormone][1], ranges[hormone][0]])
    
    elif hormone == "Progesterone":
        if day < 14:  # follicular low
            value = np.random.uniform(0.1, 1.5)
        else:  # luteal high
            value = np.interp(day, [15, 28], [1.5, ranges[hormone][1]]) + np.random.normal(0, 0.5)
        # PCOS tends to have weaker progesterone rise
        if label == "PCOS":
            value *= np.random.uniform(0.3, 0.7)

    elif hormone == "LH":
        if day == 14:  # LH surge
            value = np.random.uniform(15, 25)
        else:
            value = np.random.uniform(ranges[hormone][0], 10)
        # PCOS patients often have chronically higher LH
        if label == "PCOS":
            value *= np.random.uniform(1.2, 1.6)

    elif hormone == "FSH":
        value = np.random.uniform(*ranges[hormone])
        # PCOS → lower relative FSH
        if label == "PCOS":
            value *= np.random.uniform(0.6, 0.9)

    elif hormone == "Cortisol":
        value = np.random.uniform(*ranges[hormone])
        # PCOS → slightly elevated cortisol
        if label == "PCOS":
            value *= np.random.uniform(1.1, 1.3)

    return max(value, 0)  # no negatives

# ------------------------------
# Data generation
# ------------------------------
records = []

for pid in range(1, num_patients + 1):
    label = random.choice(["Healthy", "PCOS"])  # assign patient label
    age = random.randint(18, 45)
    bmi = round(np.random.uniform(18, 35), 1)

    for cycle in range(1, cycles_per_patient + 1):
        for day in range(1, days_per_cycle + 1):
            phase = (
                "Follicular" if day < 14 else
                "Ovulatory" if day == 14 else
                "Luteal"
            )

            estradiol = generate_hormone_curve(day, "Estradiol", label)
            progesterone = generate_hormone_curve(day, "Progesterone", label)
            lh = generate_hormone_curve(day, "LH", label)
            fsh = generate_hormone_curve(day, "FSH", label)
            cortisol = generate_hormone_curve(day, "Cortisol", label)

            records.append([
                pid, cycle, day, phase, age, bmi, estradiol, progesterone, lh, fsh, cortisol, label
            ])

# ------------------------------
# Save dataset
# ------------------------------
df = pd.DataFrame(records, columns=[
    "Patient_ID", "Cycle", "Day", "Phase", "Age", "BMI",
    "Estradiol_pg/mL", "Progesterone_ng/mL", "LH_mIU/mL",
    "FSH_mIU/mL", "Cortisol_ug/dL", "Label"
])

df.to_csv("synthetic_female_hormones.csv", index=False)
print("✅ Dataset generated and saved as synthetic_female_hormones.csv")
print("Rows:", len(df))
print(df.head())
