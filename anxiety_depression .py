# ==========================================
# Assignment 1 - Data Visualization & Interpretation
# Dataset: anxiety_depression_data.csv
# Language: Python (VS Code / Jupyter Notebook)
# ==========================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("anxiety_depression_data.csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())

# -----------------------------
# Q1. Distribution of psychological health indicators
# -----------------------------
plt.figure(figsize=(15,5))
for i, col in enumerate(["Anxiety_Score", "Depression_Score", "Stress_Level"]):
    plt.subplot(1,3,i+1)
    sns.histplot(df[col], kde=True, bins=20, color="skyblue")
    plt.title(f"Distribution of {col}")
plt.tight_layout()
plt.show()

# -----------------------------
# Q2. Sleep duration vs mental health (Stress as example)
# -----------------------------
plt.figure(figsize=(10,6))
sns.scatterplot(x="Sleep_Hours", y="Stress_Level", data=df, alpha=0.6, hue="Gender")
sns.regplot(x="Sleep_Hours", y="Stress_Level", data=df, scatter=False, color="red")
plt.title("Sleep Hours vs Stress Level")
plt.show()

# -----------------------------
# Q3. Physical activity vs Happiness (Life Satisfaction)
# -----------------------------
plt.figure(figsize=(8,5))
sns.scatterplot(x="Physical_Activity_Hrs", y="Life_Satisfaction_Score", data=df, alpha=0.6)
sns.regplot(x="Physical_Activity_Hrs", y="Life_Satisfaction_Score", data=df, scatter=False, color="red")
plt.title("Physical Activity vs Life Satisfaction")
plt.show()

# -----------------------------
# Q4. Age groups vs stress & depression
# -----------------------------
df["Age_Group"] = pd.cut(df["Age"], bins=[10,20,30,40,50,60,100],
                         labels=["10-20","21-30","31-40","41-50","51-60","60+"])

plt.figure(figsize=(12,5))
sns.boxplot(x="Age_Group", y="Stress_Level", data=df)
plt.title("Age Group vs Stress Levels")
plt.show()

plt.figure(figsize=(12,5))
sns.boxplot(x="Age_Group", y="Depression_Score", data=df)
plt.title("Age Group vs Depression Levels")
plt.show()

# -----------------------------
# Q5. Work-related factors (Job stress & workload) vs anxiety/depression
# -----------------------------
plt.figure(figsize=(12,5))
sns.scatterplot(x="Work_Stress", y="Anxiety_Score", data=df, alpha=0.6, hue="Employment_Status")
plt.title("Work Stress vs Anxiety (by Employment Status)")
plt.show()

plt.figure(figsize=(12,5))
sns.scatterplot(x="Work_Stress", y="Depression_Score", data=df, alpha=0.6, hue="Employment_Status")
plt.title("Work Stress vs Depression (by Employment Status)")
plt.show()

# -----------------------------
# Q6. Screen time is not in dataset → Use 'Sleep_Hours' & 'Substance_Use' as lifestyle proxy
# -----------------------------
# Since no Screen_Time column exists, we can analyze Loneliness vs Sleep_Hours instead
plt.figure(figsize=(10,6))
sns.scatterplot(x="Sleep_Hours", y="Loneliness_Score", data=df, alpha=0.6)
sns.regplot(x="Sleep_Hours", y="Loneliness_Score", data=df, scatter=False, color="red")
plt.title("Sleep Hours vs Loneliness Score")
plt.show()

# -----------------------------
# Q7. Top 5 factors influencing Happiness (Life Satisfaction Score)
# -----------------------------
corr = df.corr(numeric_only=True)
happiness_corr = corr["Life_Satisfaction_Score"].sort_values(ascending=False)
print("\nTop 5 Factors influencing Life Satisfaction (Happiness):\n", happiness_corr.head(6))  # includes self

plt.figure(figsize=(8,6))
sns.barplot(x=happiness_corr.head(6).index, y=happiness_corr.head(6).values)
plt.title("Top 5 Factors Correlated with Life Satisfaction")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# Q8. Recommendations (Printed)
# -----------------------------
print("\nPractical Recommendations:")
print("1. Encourage at least 30 minutes of physical activity daily to improve life satisfaction and reduce depression.")
print("2. Promote healthy sleep routines (7–8 hours) and provide stress management programs in workplaces/academic institutions.")
