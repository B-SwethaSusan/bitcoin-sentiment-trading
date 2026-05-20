import pandas as pd

# Load cleaned datasets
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

# Analyze relationship between Closed PnL and market sentiment
sentiment_groups = merged_df.groupby('classification')['Closed PnL'].agg(['count', 'mean', 'std', 'median', 'min', 'max'])

# Calculate additional metrics
sentiment_groups['profitability_ratio'] = merged_df.groupby('classification').apply(lambda x: (x['Closed PnL'] > 0).sum() / len(x))

print("Refined relationship between market sentiment and trader performance:")
print(sentiment_groups)

# Save refined analysis results
sentiment_groups.to_csv('C:/Users/Boltzmann/Documents/primetrade assignments/ai/refined_sentiment_analysis_results.csv')

print("Refined analysis completed and results saved.")