import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Select useful columns
df = df[['gender', 'SeniorCitizen', 'tenure', 'MonthlyCharges',
         'Contract', 'InternetService', 'OnlineSecurity', 'TechSupport',
         'PaymentMethod', 'Churn']]

# Clean data
df.dropna(inplace=True)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# One-hot encode categorical variables
df = pd.get_dummies(df)

X = df.drop('Churn', axis=1)
y = df['Churn']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
model = RandomForestClassifier(class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# Save model and column names
with open("churn_model.pkl", "wb") as f:
    pickle.dump((model, X.columns.tolist()), f)

print("✅ Model trained with extended features and saved.")
