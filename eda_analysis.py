import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

df = pd.read_csv("/home/claude/eda_project/social_media_sentiment.csv", parse_dates=["Timestamp"])
OUT = "/home/claude/eda_project/charts/"

# ============ 1. Data overview ============
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())
print("\nDescribe (numeric):\n", df[["Likes", "Retweets", "Comments"]].describe())

# ---- Clean ----
df_clean = df.drop_duplicates().copy()
df_clean["Comments"] = df_clean["Comments"].fillna(df_clean["Comments"].median())

# ============ 2. Sentiment distribution ============
plt.figure(figsize=(8, 5))
order = df_clean["Sentiment"].value_counts().index
sns.countplot(data=df_clean, y="Sentiment", order=order, palette="viridis")
plt.title("Post Count by Sentiment")
plt.xlabel("Number of Posts")
plt.tight_layout()
plt.savefig(OUT + "01_sentiment_distribution.png")
plt.close()

# ============ 3. Platform distribution ============
plt.figure(figsize=(6, 5))
platform_counts = df_clean["Platform"].value_counts()
plt.pie(platform_counts, labels=platform_counts.index, autopct="%1.1f%%",
        colors=sns.color_palette("pastel"), startangle=90)
plt.title("Share of Posts by Platform")
plt.tight_layout()
plt.savefig(OUT + "02_platform_share.png")
plt.close()

# ============ 4. Likes by platform (boxplot) ============
plt.figure(figsize=(8, 5))
sns.boxplot(data=df_clean, x="Platform", y="Likes", palette="Set2")
plt.title("Likes Distribution by Platform")
plt.tight_layout()
plt.savefig(OUT + "03_likes_by_platform.png")
plt.close()

# ============ 5. Likes vs Retweets correlation ============
plt.figure(figsize=(7, 6))
sns.scatterplot(data=df_clean, x="Likes", y="Retweets", hue="Platform", alpha=0.6)
corr = df_clean["Likes"].corr(df_clean["Retweets"])
plt.title(f"Likes vs Retweets (Pearson r = {corr:.2f})")
plt.tight_layout()
plt.savefig(OUT + "04_likes_vs_retweets.png")
plt.close()

# ============ 6. Correlation heatmap ============
plt.figure(figsize=(6, 5))
num_cols = ["Likes", "Retweets", "Comments"]
sns.heatmap(df_clean[num_cols].corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Engagement Metric Correlations")
plt.tight_layout()
plt.savefig(OUT + "05_correlation_heatmap.png")
plt.close()

# ============ 7. Top countries ============
plt.figure(figsize=(8, 5))
top_countries = df_clean["Country"].value_counts().head(8)
sns.barplot(x=top_countries.values, y=top_countries.index, palette="crest")
plt.title("Top Countries by Post Volume")
plt.xlabel("Number of Posts")
plt.tight_layout()
plt.savefig(OUT + "06_top_countries.png")
plt.close()

# ============ 8. Posts over time (monthly trend by platform) ============
df_clean["YearMonth"] = df_clean["Timestamp"].dt.to_period("M").dt.to_timestamp()
trend = df_clean.groupby(["YearMonth", "Platform"]).size().reset_index(name="Posts")
plt.figure(figsize=(11, 5))
sns.lineplot(data=trend, x="YearMonth", y="Posts", hue="Platform", marker="o")
plt.title("Monthly Post Volume by Platform")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUT + "07_monthly_trend.png")
plt.close()

# ============ 9. Posting activity by hour of day ============
plt.figure(figsize=(9, 5))
sns.histplot(data=df_clean, x="Hour", bins=24, kde=True, color="teal")
plt.title("Posting Activity by Hour of Day")
plt.xlabel("Hour (24h)")
plt.tight_layout()
plt.savefig(OUT + "08_hourly_activity.png")
plt.close()

# ============ 10. Top hashtags ============
all_tags = df_clean["Hashtags"].str.split().explode()
top_tags = all_tags.value_counts().head(12)
plt.figure(figsize=(8, 6))
sns.barplot(x=top_tags.values, y=top_tags.index, palette="flare")
plt.title("Top 12 Hashtags")
plt.xlabel("Frequency")
plt.tight_layout()
plt.savefig(OUT + "09_top_hashtags.png")
plt.close()

# ============ 11. Avg engagement by sentiment ============
plt.figure(figsize=(9, 5))
avg_eng = df_clean.groupby("Sentiment")[["Likes", "Retweets"]].mean().sort_values("Likes", ascending=False)
avg_eng.plot(kind="bar", figsize=(9, 5), color=["#4C72B0", "#DD8452"])
plt.title("Average Likes & Retweets by Sentiment")
plt.ylabel("Average count")
plt.tight_layout()
plt.savefig(OUT + "10_engagement_by_sentiment.png")
plt.close()

print("\nAll charts saved to", OUT)

# Save a few key stats to a text summary used by the notebook/report
summary = {
    "n_rows_raw": int(df.shape[0]),
    "n_rows_clean": int(df_clean.shape[0]),
    "duplicates_removed": int(df.duplicated().sum()),
    "missing_comments_filled": int(df["Comments"].isna().sum()),
    "likes_retweets_corr": round(float(corr), 3),
    "top_platform": df_clean["Platform"].value_counts().idxmax(),
    "top_country": df_clean["Country"].value_counts().idxmax(),
    "top_sentiment": df_clean["Sentiment"].value_counts().idxmax(),
    "avg_likes": round(float(df_clean["Likes"].mean()), 1),
    "avg_retweets": round(float(df_clean["Retweets"].mean()), 1),
}
import json
with open("/home/claude/eda_project/summary_stats.json", "w") as f:
    json.dump(summary, f, indent=2)
print(summary)
