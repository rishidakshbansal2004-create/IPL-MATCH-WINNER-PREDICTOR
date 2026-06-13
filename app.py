import streamlit as st
import pandas as pd
import pickle

# Load model
with open("best_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load encoders
with open("encoders.pkl", "rb") as file:
    encoders = pickle.load(file)

st.set_page_config(
    page_title="IPL Match Winner Predictor",
    page_icon="🏏"
)

st.title("🏏 IPL Match Winner Predictor")

team_options = sorted(
    list(encoders["team1"].classes_)
)

venue_options = sorted(
    list(encoders["venue"].classes_)
)

# Basic Match Information

season = st.number_input(
    "Season",
    min_value=2008,
    max_value=2035,
    value=2025
)

team1 = st.selectbox(
    "Team 1",
    team_options
)

team2 = st.selectbox(
    "Team 2",
    [team for team in team_options if team != team1]
)

venue = st.selectbox(
    "Venue",
    venue_options
)

toss_winner = st.selectbox(
    "Toss Winner",
    [team1, team2]
)

toss_decision = st.selectbox(
    "Toss Decision",
    list(encoders["toss_decision"].classes_)
)

st.markdown("---")

st.subheader("Recent Form")

team1_recent_wins = st.slider(
    f"{team1} Wins In Last 10 Matches",
    min_value=0,
    max_value=10,
    value=5
)

team2_recent_wins = st.slider(
    f"{team2} Wins In Last 10 Matches",
    min_value=0,
    max_value=10,
    value=5
)

st.markdown("---")

st.subheader("Head-to-Head")

h2h_difference = st.slider(
    "H2H Difference In Last 5 Meetings",
    min_value=-5,
    max_value=5,
    value=0,
    help="""
+5 = Team 1 won all last 5 meetings

+3 = Team 1 leads 4-1

+1 = Team 1 leads 3-2

0 = Even

-1 = Team 2 leads 3-2

-3 = Team 2 leads 4-1

-5 = Team 2 won all last 5 meetings
"""
)

if st.button("Predict Winner"):

    team1_form = team1_recent_wins / 10
    team2_form = team2_recent_wins / 10

    form_advantage = (
        team1_form -
        team2_form
    )

    input_df = pd.DataFrame([{
        "season": season,
        "venue": encoders["venue"].transform(
            [venue]
        )[0],
        "team1": encoders["team1"].transform(
            [team1]
        )[0],
        "team2": encoders["team2"].transform(
            [team2]
        )[0],
        "toss_winner": encoders["toss_winner"].transform(
            [toss_winner]
        )[0],
        "toss_decision": encoders["toss_decision"].transform(
            [toss_decision]
        )[0],
        "team1_form": team1_form,
        "team2_form": team2_form,
        "form_advantage": form_advantage,
        "h2h_difference_inPast": h2h_difference
    }])

    prediction = model.predict(
        input_df
    )[0]

    winner = encoders[
        "match_winner"
    ].inverse_transform(
        [prediction]
    )[0]

    st.success(
        f"🏆 Predicted Winner: {winner}"
    )

    st.subheader("Feature Summary")

    st.write(
        f"**{team1} Form:** {team1_form:.2f}"
    )

    st.write(
        f"**{team2} Form:** {team2_form:.2f}"
    )

    st.write(
        f"**Form Advantage:** {form_advantage:.2f}"
    )

    st.write(
        f"**H2H Difference:** {h2h_difference}"
    )