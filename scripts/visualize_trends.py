import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load refined analysis results
analysis_results_path = 'C:/Users/Boltzmann/Documents/primetrade assignments/ai/refined_sentiment_analysis_results.csv'
sentiment_groups = pd.read_csv(analysis_results_path)

# Plot mean Closed PnL by market sentiment
plt.figure(figsize=(10, 6))
sns.barplot(x='classification', y='mean', data=sentiment_groups, palette='viridis')
plt.title('Mean Closed PnL by Market Sentiment', fontsize=16)
plt.xlabel('Market Sentiment', fontsize=12)
plt.ylabel('Mean Closed PnL', fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('C:/Users/Boltzmann/Documents/primetrade assignments/ai/enhanced_mean_pnl_by_sentiment.png')
plt.show()

# Plot profitability ratio by market sentiment
plt.figure(figsize=(10, 6))
sns.barplot(x='classification', y='profitability_ratio', data=sentiment_groups, palette='coolwarm')
plt.title('Profitability Ratio by Market Sentiment', fontsize=16)
plt.xlabel('Market Sentiment', fontsize=12)
plt.ylabel('Profitability Ratio', fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('C:/Users/Boltzmann/Documents/primetrade assignments/ai/profitability_ratio_by_sentiment.png')
plt.show()

print("Enhanced visualizations saved.")