import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# ⚙️ Page Configuration
# ------------------------------
st.set_page_config(
    page_title="ODI World Cup Final Predictor",
    page_icon="🏏",
    layout="wide"
)

st.title("🏆 ODI World Cup Final Prediction Dashboard")
st.markdown("### Predict the Match Winner — India 🆚 South Africa")

# ------------------------------
# 📂 Load Dataset
# ------------------------------
df = pd.read_csv("india_vs_sa_odi_dataset.csv")

# ------------------------------
# 🔢 Encode Categorical Columns
# ------------------------------
le_dict = {}
for col in ['venue', 'team1', 'team2', 'toss_winner', 'winner']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# ------------------------------
# 🎯 Define Features and Target
# ------------------------------
X = df[['venue', 'team1', 'team2', 'toss_winner']]
y_winner = df['winner']

# ------------------------------
# 🧠 Train Model
# ------------------------------
winner_model = RandomForestClassifier(random_state=42)
winner_model.fit(X, y_winner)

# ------------------------------
# 🏏 Sidebar Inputs
# ------------------------------
st.sidebar.header("⚙️ Match Setup")

col1, col2 = st.sidebar.columns(2)
venue = st.sidebar.selectbox("🏟️ Venue", le_dict['venue'].classes_)
team1 = col1.selectbox("🇮🇳 Team 1", le_dict['team1'].classes_)
team2 = col2.selectbox("🇿🇦 Team 2", le_dict['team2'].classes_)
toss_winner = st.sidebar.selectbox("🪙 Toss Winner", le_dict['toss_winner'].classes_)

# Convert input to DataFrame for prediction
input_df = pd.DataFrame({
    'venue': [le_dict['venue'].transform([venue])[0]],
    'team1': [le_dict['team1'].transform([team1])[0]],
    'team2': [le_dict['team2'].transform([team2])[0]],
    'toss_winner': [le_dict['toss_winner'].transform([toss_winner])[0]]
})

# ------------------------------
# 🧩 Prediction Button
# ------------------------------
if st.sidebar.button("🎯 Predict ODI Final Winner"):
    winner_pred = winner_model.predict(input_df)[0]
    winner_name = le_dict['winner'].inverse_transform([winner_pred])[0]

    # Result Card
    st.markdown("---")
    st.markdown("## 🏁 **Final Match Prediction**")
    st.metric("🏆 Predicted Match Winner", winner_name)
    st.balloons()

# ------------------------------
# 📊 EDA Visualization Section
# ------------------------------
st.markdown("---")
st.subheader("📈 Historical Insights")

fig, ax = plt.subplots(figsize=(8,4))
sns.countplot(y=df['winner'], ax=ax)
ax.set_title("Match Wins by Team", fontsize=14)
st.pyplot(fig)

st.caption("📊 Data source: India vs South Africa Women ODI Matches")
