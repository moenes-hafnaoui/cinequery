import pandas as pd

print("🔍 Loading movie data...")
df = pd.read_csv("tmdb_5000_movies.csv", low_memory=False)

print(f"✅ Total movies: {len(df)}")
print(f"✅ Columns: {list(df.columns)}")

# Show first 2 movies
if 'title' in df.columns:
    sample_cols = ["title"]
    if 'release_date' in df.columns:
        sample_cols.append("release_date")
    if 'vote_average' in df.columns:
        sample_cols.append("vote_average")
    if 'genres' in df.columns:
        sample_cols.append("genres")
    
    sample = df[sample_cols].head(2)
    print("\n🎬 Sample movies:")
    print(sample.to_string(index=False))
else:
    print("⚠️ 'title' column not found. Check your CSV structure.")