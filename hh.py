import pandas as pd

df = pd.read_csv("cleaned_ipl_matches.csv")

print("\nTOTAL VENUES:")
print(df["venue"].nunique())

print("\nWIN COUNT BY TEAM:\n")

win_count = df["match_winner"].value_counts()

for team, wins in win_count.items():
    print(f"{team}: {wins}")