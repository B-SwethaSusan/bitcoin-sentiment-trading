import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load cleaned and merged dataset
fear_greed_path = 'C:/Users/Boltzmann/Documents/primetrade assignments/ai/cleaned_fear_greed.csv'
historical_data_path = 'C:/Users/Boltzmann/Documents/primetrade assignments/ai/cleaned_historical_data.csv'

fear_greed_df = pd.read_csv(fear_greed_path)
historical_data_df = pd.read_csv(historical_data_path)

# Ensure 'date' columns are datetime
fear_greed_df['date'] = pd.to_datetime(fear_greed_df['date'])
historical_data_df['Timestamp IST'] = pd.to_datetime(historical_data_df['Timestamp IST'])
historical_data_df['date'] = pd.to_datetime(historical_data_df['Timestamp IST'].dt.date)

# Merge datasets on date
merged_df = pd.merge(historical_data_df, fear_greed_df, how='inner', on='date')

# Feature engineering
merged_df['profit'] = (merged_df['Closed PnL'] > 0).astype(int)  # Binary target variable
features = ['Execution Price', 'Size USD', 'Side', 'classification']

# Encode categorical variables
merged_df = pd.get_dummies(merged_df, columns=['Side', 'classification'], drop_first=True)

# Prepare data for training
X = merged_df.drop(columns=['profit', 'Closed PnL', 'Timestamp IST', 'date', 'Account', 'Coin'])
y = merged_df['profit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Classifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Save the model
import joblib
joblib.dump(model, 'C:/Users/Boltzmann/Documents/primetrade assignments/ai/trading_model.pkl')

print("Model trained and saved.")