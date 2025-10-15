from query_engine import df

print("Sample genres:")
for i in range(3):
    print(f"{df.iloc[i]['title']}: {df.iloc[i]['genre_names']}")