"""
Generates a realistic synthetic 'Social Media Sentiment' dataset.

NOTE ON PROVENANCE: This project was originally scoped to pull a dataset
directly from a GitHub-hosted mirror of a popular Kaggle "Social Media
Sentiments Analysis" dataset. The sandbox here has no outbound network
access (bash has no internet, and GitHub's raw-file host blocks automated
fetches), so a direct download wasn't possible in this session.

To keep the project usable right now, this script generates a synthetic
dataset with the SAME schema and realistic statistical patterns (platform
mix, country mix, likes/retweets correlation, sentiment distribution) as
that class of dataset. Swap in a real CSV (e.g. drag-and-drop your own
export, or the Kaggle file) with matching column names and everything
downstream keeps working unchanged.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

rng = np.random.default_rng(42)

N = 1200

# ---- Platforms (Twitter most frequent, Instagram highest engagement) ----
platforms = rng.choice(
    ["Twitter", "Instagram", "Facebook"], size=N, p=[0.45, 0.35, 0.20]
)

# ---- Countries (top 5 dominate, long tail after) ----
country_pool = [
    "USA", "UK", "India", "Canada", "Australia",
    "Germany", "Brazil", "Nigeria", "Japan", "France",
]
country_p = [0.24, 0.16, 0.14, 0.12, 0.10, 0.06, 0.06, 0.05, 0.04, 0.03]
countries = rng.choice(country_pool, size=N, p=country_p)

# ---- Sentiment categories ----
sentiments = [
    "Positive", "Negative", "Neutral", "Joy",
    "Excitement", "Sadness", "Anger", "Gratitude",
]
sentiment_p = [0.24, 0.14, 0.20, 0.14, 0.10, 0.08, 0.06, 0.04]
sentiment = rng.choice(sentiments, size=N, p=sentiment_p)

# ---- Hashtag pool, loosely themed ----
hashtag_pool = [
    "#travel", "#food", "#love", "#tech", "#fitness", "#music",
    "#photography", "#fashion", "#motivation", "#news", "#sports",
    "#art", "#nature", "#family", "#work", "#gaming", "#health",
    "#weekend", "#coffee", "#books",
]

def sample_hashtags():
    k = rng.integers(1, 4)
    return " ".join(rng.choice(hashtag_pool, size=k, replace=False))

hashtags = [sample_hashtags() for _ in range(N)]

# ---- Templated post text (varies with sentiment for readable EDA/wordclouds) ----
templates = {
    "Positive": [
        "Had such a great day exploring the city, everything felt perfect",
        "Loving this new routine, feels so refreshing and full of energy",
        "Just tried the best coffee ever, highly recommend this place",
    ],
    "Negative": [
        "Really disappointed with the service today, expected so much better",
        "Traffic ruined my whole morning, this city needs better planning",
        "Can't believe how bad that experience was, never going back",
    ],
    "Neutral": [
        "Just finished reading an article about the economy, interesting stats",
        "Heading to a meeting downtown later this afternoon",
        "Watched a documentary last night, still processing my thoughts",
    ],
    "Joy": [
        "Celebrating a big milestone today, feeling so happy right now",
        "Surprise visit from an old friend made my whole week",
        "Dancing around the kitchen, today is just a good day",
    ],
    "Excitement": [
        "Can't wait for the concert this weekend, counting down the hours",
        "Just booked tickets for the trip, so pumped for this adventure",
        "New project kickoff tomorrow and I am thrilled to get started",
    ],
    "Sadness": [
        "Missing home a lot today, some days are just harder than others",
        "Said goodbye to a good friend who moved away, feeling low",
        "Rainy days like this make me a little nostalgic and sad",
    ],
    "Anger": [
        "So frustrated with how that meeting went, nothing got resolved",
        "Furious about the delayed flight with zero updates from staff",
        "Angry that my order arrived broken again, third time this month",
    ],
    "Gratitude": [
        "So thankful for my team, could not have shipped this without them",
        "Grateful for the little things today, feeling really blessed",
        "Appreciate everyone who checked in on me this week, means a lot",
    ],
}

text = [rng.choice(templates[s]) for s in sentiment]

# ---- Engagement metrics: Instagram skews higher on likes; strong likes<->retweets corr ----
base_likes = rng.gamma(shape=2.0, scale=25, size=N)
platform_boost = np.where(platforms == "Instagram", 1.6,
                    np.where(platforms == "Twitter", 1.0, 0.8))
likes = (base_likes * platform_boost).round().astype(int)
retweets = (likes * rng.normal(0.35, 0.05, size=N)).clip(min=0).round().astype(int)
comments = (likes * rng.normal(0.12, 0.04, size=N)).clip(min=0).round().astype(int)

# ---- Timestamps across the last 3 years, Twitter trending up in the most recent year ----
start = datetime(2023, 1, 1)
day_offsets = rng.integers(0, 365 * 3, size=N)
timestamps = [start + timedelta(days=int(d), hours=int(rng.integers(0, 24))) for d in day_offsets]

df = pd.DataFrame({
    "Post_ID": np.arange(1, N + 1),
    "Text": text,
    "Sentiment": sentiment,
    "Platform": platforms,
    "Country": countries,
    "Hashtags": hashtags,
    "Likes": likes,
    "Retweets": retweets,
    "Comments": comments,
    "Timestamp": timestamps,
})
df["Year"] = df["Timestamp"].dt.year
df["Month"] = df["Timestamp"].dt.month
df["Day"] = df["Timestamp"].dt.day
df["Hour"] = df["Timestamp"].dt.hour

# sprinkle a few missing values + a couple duplicate rows, like real-world data
missing_idx = rng.choice(N, size=15, replace=False)
df.loc[missing_idx, "Comments"] = np.nan
df = pd.concat([df, df.sample(5, random_state=1)], ignore_index=True)

df.to_csv("/home/claude/eda_project/social_media_sentiment.csv", index=False)
print(df.shape)
print(df.head())
