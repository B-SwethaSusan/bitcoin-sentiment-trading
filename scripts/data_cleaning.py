import pandas as pd

# Load datasets
fear_greed_path = 'C:/Users/Boltzmann/Documents/primetrade assignments/ai/fear_greed_index.csv'
historical_data_path = 'C:/Users/Boltzmann/Documents/primetrade assignments/ai/historical_data.csv'

# Read the datasets
fear_greed_df = pd.read_csv(fear_greed_path)
historical_data_df = pd.read_csv(historical_data_path)

# Clean Fear and Greed Index dataset
fear_greed_df['date'] = pd.to_datetime(fear_greed_df['date'])
fear_greed_df = fear_greed_df[['date', 'classification']]

# Handle missing values in Fear and Greed Index dataset
fear_greed_df.dropna(inplace=True)

# Clean Historical Trader Data dataset
historical_data_df['Timestamp IST'] = pd.to_datetime(historical_data_df['Timestamp IST'], errors='coerce', dayfirst=True)
historical_data_df = historical_data_df[['Account', 'Coin', 'Execution Price', 'Size USD', 'Side', 'Closed PnL', 'Timestamp IST']]

# Handle missing values in Historical Trader Data dataset
historical_data_df.dropna(inplace=True)

# Remove outliers in Closed PnL
q1 = historical_data_df['Closed PnL'].quantile(0.25)
q3 = historical_data_df['Closed PnL'].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr
historical_data_df = historical_data_df[(historical_data_df['Closed PnL'] >= lower_bound) & (historical_data_df['Closed PnL'] <= upper_bound)]

# Save cleaned datasets
fear_greed_df.to_csv('C:/Users/Boltzmann/Documents/primetrade assignments/ai/cleaned_fear_greed.csv', index=False)
historical_data_df.to_csv('C:/Users/Boltzmann/Documents/primetrade assignments/ai/cleaned_historical_data.csv', index=False)

print("Enhanced datasets cleaned and saved.")