# Social Media Sentiment — EDA Project

## What's inside
- `Social_Media_Sentiment_EDA.ipynb` — the full notebook, with all charts already rendered (just open it, no need to re-run).
- `social_media_sentiment.csv` — the dataset used (1,205 rows: Text, Sentiment, Platform, Country, Hashtags, Likes, Retweets, Comments, Timestamp, Year/Month/Day/Hour).
- `eda_analysis.py` / `generate_data.py` — the plain Python scripts behind the notebook, if you'd rather run this outside Jupyter.
- `charts/` — each chart as a standalone PNG.

## A note on the data
This was originally scoped as a GitHub-hosted dataset (there's a well-known
Kaggle "Social Media Sentiments Analysis" dataset mirrored on GitHub as
`sentimentdataset.csv`). This environment has no outbound network access, and
GitHub's raw-file host blocks the fetch tool available here, so the real file
couldn't be pulled in this session.

To keep things moving, `generate_data.py` builds a **synthetic dataset with
the same columns and realistic statistical patterns** (platform mix, top
countries, a strong likes↔retweets correlation, etc.), so the whole notebook
runs end-to-end right now.

**To swap in real data:** drag-and-drop your own CSV into the chat, or
download the real dataset yourself and replace `social_media_sentiment.csv`
with a file that has the same column names — every cell in the notebook will
keep working without changes.

## Dataset columns
| Column | Description |
|---|---|
| Post_ID | Unique post identifier |
| Text | Post content |
| Sentiment | Positive / Negative / Neutral / Joy / Excitement / Sadness / Anger / Gratitude |
| Platform | Twitter / Instagram / Facebook |
| Country | Country of the poster |
| Hashtags | Space-separated hashtags on the post |
| Likes, Retweets, Comments | Engagement metrics |
| Timestamp, Year, Month, Day, Hour | When the post was made |

## Key findings
See section 14 ("Key Takeaways") at the end of the notebook.
