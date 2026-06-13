import pandas as pd

df = pd.read_csv("cleaned_ipl_matches.csv")

df["match_date"] = pd.to_datetime(df["match_date"])
df = df.sort_values("match_date").reset_index(drop=True)

team1_form = []
team2_form = []
form_advantage = []
h2h_difference = []

for _, row in df.iterrows():

    team1 = row["team1"]
    team2 = row["team2"]
    match_date = row["match_date"]

    past_matches = df[df["match_date"] < match_date]

    # Team1 last 10 matches
    team1_matches = past_matches[
        (past_matches["team1"] == team1) |
        (past_matches["team2"] == team1)
    ].tail(10)

    team1_wins = len(
        team1_matches[
            team1_matches["match_winner"] == team1
        ]
    )

    t1_form = (
        team1_wins / len(team1_matches)
        if len(team1_matches) > 0
        else 0.5
    )

    team1_form.append(t1_form)

    # Team2 last 10 matches
    team2_matches = past_matches[
        (past_matches["team1"] == team2) |
        (past_matches["team2"] == team2)
    ].tail(10)

    team2_wins = len(
        team2_matches[
            team2_matches["match_winner"] == team2
        ]
    )

    t2_form = (
        team2_wins / len(team2_matches)
        if len(team2_matches) > 0
        else 0.5
    )

    team2_form.append(t2_form)

    form_advantage.append(t1_form - t2_form)

    # Head-to-head last 5 meetings
    h2h_matches = past_matches[
        (
            (past_matches["team1"] == team1) &
            (past_matches["team2"] == team2)
        )
        |
        (
            (past_matches["team1"] == team2) &
            (past_matches["team2"] == team1)
        )
    ].tail(5)

    team1_h2h_wins = len(
        h2h_matches[h2h_matches["match_winner"] == team1]
    )

    team2_h2h_wins = len(
        h2h_matches[h2h_matches["match_winner"] == team2]
    )

    h2h_difference.append(
        team1_h2h_wins - team2_h2h_wins
    )

df["team1_form"] = team1_form
df["team2_form"] = team2_form
df["form_advantage"] = form_advantage
df["h2h_difference_inPast"] = h2h_difference

df.drop(columns=["match_date"], errors="ignore", inplace=True)

df.to_csv("ipl_featured.csv", index=False)

print("ipl_featured.csv created successfully")