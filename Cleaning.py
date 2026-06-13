import pandas as pd

matches = pd.read_csv("ipl_matches_data-selected-columns-2.csv")
teams = pd.read_csv("teams.csv")

print("Original Shape:", matches.shape)

# Remove missing values
matches = matches.dropna()

# Remove leading/trailing spaces
matches["venue"] = matches["venue"].str.strip()
matches["toss_decision"] = matches["toss_decision"].str.strip()

# Create team id -> team name mapping
team_map = dict(
    zip(
        teams["team_id"],
        teams["team_name"]
    )
)

# Replace ids with team names
matches["team1"] = matches["team1"].map(team_map)
matches["team2"] = matches["team2"].map(team_map)
matches["toss_winner"] = matches["toss_winner"].map(team_map)
matches["match_winner"] = matches["match_winner"].map(team_map)

def clean_venue(venue):

    if "Rajiv" in venue:
        return "Rajiv Gandhi Stadium"

    elif "Chinnaswamy" in venue:
        return "M Chinnaswamy Stadium"

    elif "Wankhede" in venue:
        return "Wankhede Stadium"

    elif "Eden " in venue:
        return "Eden Gardens"

    elif "Chidambaram" in venue or "Chepauk" in venue:
        return "MA Chidambaram Stadium"

    elif "Kotla" in venue or "Arun" in venue:
        return "Arun Jaitley Stadium"
    elif "Rajasekhara" in venue:
        return "ACA-VDCA Cricket Stadium"

    elif "Brabourne" in venue:
        return "Brabourne Stadium"

    elif "DY Patil" in venue:
        return "DY Patil Sports Academy"

    elif "Himachal Pradesh Cricket Association" in venue:
        return "HPCA Stadium"

    elif "Punjab Cricket Association" in venue:
        return "Mohali Stadium"

    elif "Sawai Mansingh" in venue:
        return "Sawai Mansingh Stadium"
 
    elif "Maharashtra Cricket Association" in venue:
        return "MCA Pune Stadium"

    elif "Maharaja Yadavindra" in venue:
        return "Mullanpur Stadium"

    else:
        return venue


matches["venue"] = matches["venue"].apply(clean_venue)
# Remove rows where mapping failed
matches = matches.dropna()

print("Cleaned Shape:", matches.shape)

print("\nMissing Values:")
print(matches.isnull().sum())

print("\nUnique Teams:")
print(matches["match_winner"].nunique())

matches.to_csv(
    "cleaned_ipl_matches.csv",
    index=False
)

print("\ncleaned_ipl_matches.csv created successfully!")