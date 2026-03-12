import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
# Load Dataset
df = pd.read_excel('world_happiness_2025.xls')
print(df.columns)
# Remove rows with missing values
df = df.dropna()
# Create 3-Class Target from Happiness Score
score = df['Ladder score']
conditions = [
    score < 4.5,
    (score >= 4.5) & (score < 6),
    score >= 6
]
choices = [0, 1, 2]
df['HappinessClass'] = np.select(conditions, choices)
y = df['HappinessClass']
# Features and Target
X = df[['Explained by: Log GDP per capita',
        'Explained by: Social support',
        'Explained by: Healthy life expectancy',
        'Explained by: Freedom to make life choices',
        'Explained by: Generosity',
        'Explained by: Perceptions of corruption']]
y = df['HappinessClass']
# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42, stratify=y
)
# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Naive Bayes Model
nb_model = GaussianNB()

nb_model.fit(X_train_scaled, y_train)
# Predictions and Metrics
y_pred = nb_model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n",
classification_report(y_test, y_pred, target_names=['Low', 'Medium', 'High']))
cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j], ha='center', va='center')

plt.show()