import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="StudyMate AI", page_icon="🎓", layout="wide")

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "StudentsPerformance.csv"
SUBJECTS = ["math score", "reading score", "writing score"]
FEATURES = ["gender", "race/ethnicity", "parental level of education", "lunch", "test preparation course"]
FRIENDLY = {"math score": "Mathematics", "reading score": "Reading", "writing score": "Writing"}

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data[SUBJECTS]
    categorical = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), FEATURES)],
        remainder="drop"
    )
    pipeline = Pipeline([
        ("preprocessor", categorical),
        ("model", RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2))
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    metrics = {
        "mae": mean_absolute_error(y_test, pred),
        "r2": r2_score(y_test, pred)
    }
    return pipeline, metrics

def score_band(score):
    if score < 40:
        return "Needs strong support"
    if score < 60:
        return "Needs improvement"
    if score < 75:
        return "Good progress"
    return "Strong performance"

def make_plan(scores):
    plan = []
    for subject, score in scores.items():
        name = FRIENDLY[subject]
        if score < 40:
            task = "Start with fundamentals, study in 25-minute blocks, and solve 5 guided questions daily."
        elif score < 60:
            task = "Revise core concepts, make short notes, and practise 10 questions daily."
        elif score < 75:
            task = "Practise mixed questions, review mistakes, and take one timed quiz every two days."
        else:
            task = "Maintain your level with advanced exercises, timed practice, and weekly revision."
        plan.append((name, float(score), task))
    return plan

def chatbot_reply(message, data):
    q = message.lower().strip()
    avg = data[SUBJECTS].mean()
    overall = data[SUBJECTS].to_numpy().mean()
    if any(k in q for k in ["hello", "hi", "hey"]):
        return "Hello! 👋 I’m StudyMate. Ask me about study tips, subjects, the dataset, score prediction, or how to improve your performance."
    if any(k in q for k in ["dataset", "data", "column", "record"]):
        return (f"The dataset contains {len(data)} student records and {len(data.columns)} columns. "
                f"It includes student background details, test-preparation status, and Math, Reading, and Writing scores. "
                f"There are {int(data.isna().sum().sum())} missing values.")
    if "average" in q or "mean" in q or "highest subject" in q:
        best = avg.idxmax()
        low = avg.idxmin()
        return (f"Dataset average scores: Mathematics {avg['math score']:.1f}, "
                f"Reading {avg['reading score']:.1f}, Writing {avg['writing score']:.1f}. "
                f"The highest average is {FRIENDLY[best]}; the lowest is {FRIENDLY[low]}.")
    if "math" in q:
        return "For Mathematics: understand one concept at a time, write the formula, solve worked examples, then practise 10–15 problems. Keep an error notebook for mistakes."
    if "reading" in q:
        return "For Reading: read a short passage daily, identify the main idea, underline keywords, learn unfamiliar vocabulary, and practise comprehension questions."
    if "writing" in q:
        return "For Writing: practise one paragraph daily, plan with an introduction–body–conclusion structure, check grammar, and rewrite using feedback."
    if any(k in q for k in ["study plan", "timetable", "schedule", "routine"]):
        return "Try this 2-hour routine: 30 min on your weakest subject, 10 min break, 30 min on the next subject, 10 min break, 25 min practice questions, and 15 min reviewing mistakes. Adjust it to your available time."
    if any(k in q for k in ["improve", "better", "tips", "weak", "low score"]):
        return "To improve: (1) identify your weakest subject, (2) set one small daily target, (3) practise questions instead of only rereading, (4) review mistakes, and (5) take a weekly self-test. Consistency matters more than long study sessions."
    if any(k in q for k in ["prepare", "preparation", "exam", "test"]):
        return "For exam preparation: list topics, prioritise difficult chapters, use active recall, solve timed practice papers, and revise errors. The dataset also lets you compare students who completed test preparation with those who did not."
    if "prediction" in q or "predict" in q or "random forest" in q:
        return "The app uses a Random Forest regression model trained on the supplied dataset to estimate Math, Reading, and Writing scores from the available student profile fields. These are estimates, not guaranteed results."
    if "overall" in q or "average score" in q:
        return f"The overall average across the three subjects in this dataset is {overall:.1f}/100. This describes the dataset, not an individual student's result."
    return "I can help with Math, Reading, Writing, study plans, exam preparation, dataset insights, and how score prediction works. Try asking: 'How can I improve in math?'"

data = load_data()
model, metrics = train_model(data)

st.sidebar.title("🎓 StudyMate AI")
page = st.sidebar.radio("Navigate", ["Home Dashboard", "AI Study Assistant", "Score Predictor", "Dataset Explorer", "About Project"])
st.sidebar.caption("Local AI • No API key • No external model")

if page == "Home Dashboard":
    st.title("🎓 AI-Powered Study Assistant")
    st.write("Understand student performance, estimate subject scores, and get practical study guidance.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Student records", f"{len(data):,}")
    c2.metric("Dataset features", len(data.columns))
    c3.metric("Overall average", f"{data[SUBJECTS].to_numpy().mean():.1f}/100")
    c4.metric("Missing values", int(data.isna().sum().sum()))
    st.subheader("Average score by subject")
    avg_df = data[SUBJECTS].mean().rename(index=FRIENDLY).rename("Average score").reset_index()
    avg_df.columns = ["Subject", "Average score"]
    st.plotly_chart(px.bar(avg_df, x="Subject", y="Average score", color="Subject", range_y=[0,100],
                          text_auto=".1f", title="Average student scores"), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(data, x="math score", nbins=20, title="Mathematics score distribution"), use_container_width=True)
    with right:
        prep = data.groupby("test preparation course")[SUBJECTS].mean().reset_index()
        prep = prep.melt(id_vars="test preparation course", var_name="Subject", value_name="Average")
        prep["Subject"] = prep["Subject"].map(FRIENDLY)
        st.plotly_chart(px.bar(prep, x="Subject", y="Average", color="test preparation course",
                               barmode="group", title="Average scores by test preparation"), use_container_width=True)
    st.info("Use **Score Predictor** to estimate scores from the available profile fields, or **AI Study Assistant** for study guidance.")

elif page == "AI Study Assistant":
    st.title("💬 AI Study Assistant")
    st.write("Ask questions about study strategies, subjects, exam preparation, or this dataset.")
    st.caption("This is a local intent-based educational chatbot. It does not call an external generative AI model.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [{"role":"assistant","content":"Hi! I’m StudyMate. How can I help you study today?"}]
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    prompt = st.chat_input("Ask something, e.g. How can I improve in mathematics?")
    if prompt:
        st.session_state.chat_history.append({"role":"user","content":prompt})
        answer = chatbot_reply(prompt, data)
        st.session_state.chat_history.append({"role":"assistant","content":answer})
        st.rerun()
    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

elif page == "Score Predictor":
    st.title("🧠 Student Performance Predictor")
    st.write("Enter the profile details available in the CSV. The trained Random Forest model estimates the three subject scores.")
    options = {col: sorted(data[col].dropna().unique().tolist()) for col in FEATURES}
    with st.form("prediction_form"):
        a,b = st.columns(2)
        with a:
            gender = st.selectbox("Gender", options["gender"])
            race = st.selectbox("Race / ethnicity group", options["race/ethnicity"])
            parent = st.selectbox("Parental level of education", options["parental level of education"])
        with b:
            lunch = st.selectbox("Lunch", options["lunch"])
            prep = st.selectbox("Test preparation course", options["test preparation course"])
        submitted = st.form_submit_button("Predict performance", type="primary")
    if submitted:
        row = pd.DataFrame([{
            "gender":gender, "race/ethnicity":race, "parental level of education":parent,
            "lunch":lunch, "test preparation course":prep
        }])
        predictions = np.clip(model.predict(row)[0], 0, 100)
        scores = dict(zip(SUBJECTS, predictions))
        st.subheader("Estimated scores")
        cols = st.columns(3)
        for col, (subject, score) in zip(cols, scores.items()):
            col.metric(FRIENDLY[subject], f"{score:.1f}/100", score_band(score))
        st.caption("Predictions are statistical estimates based on patterns in this dataset; they are not guarantees or a measure of a student's ability.")
        st.subheader("Personalized study recommendations")
        plan = make_plan(scores)
        for name, score, task in plan:
            st.markdown(f"**{name} — {score:.1f}/100**")
            st.write(task)
        plan_df = pd.DataFrame(plan, columns=["Subject","Predicted score","Recommendation"])
        st.download_button("⬇️ Download study plan (CSV)", plan_df.to_csv(index=False).encode("utf-8"),
                           file_name="personalized_study_plan.csv", mime="text/csv")
        st.subheader("Model evaluation")
        m1,m2 = st.columns(2)
        m1.metric("Mean Absolute Error", f"{metrics['mae']:.2f} marks")
        m2.metric("R² score", f"{metrics['r2']:.3f}")
        st.caption("Evaluation uses a held-out test split from the supplied dataset. Accuracy may vary for new student groups.")

elif page == "Dataset Explorer":
    st.title("📊 Dataset Explorer")
    st.write("Explore the exact records included in the uploaded dataset.")
    col1,col2 = st.columns(2)
    with col1:
        subject = st.selectbox("Choose subject distribution", SUBJECTS, format_func=lambda x: FRIENDLY[x])
    with col2:
        group = st.selectbox("Filter by test preparation", ["All"] + sorted(data["test preparation course"].unique().tolist()))
    view = data if group == "All" else data[data["test preparation course"] == group]
    st.metric("Rows displayed", len(view))
    st.plotly_chart(px.histogram(view, x=subject, nbins=20, title=f"{FRIENDLY[subject]} score distribution"), use_container_width=True)
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Download filtered dataset", view.to_csv(index=False).encode("utf-8"),
                       file_name="student_performance_filtered.csv", mime="text/csv")
    st.subheader("Correlation between subject scores")
    fig, ax = plt.subplots(figsize=(7,4))
    sns.heatmap(data[SUBJECTS].corr(), annot=True, cmap="Blues", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

else:
    st.title("ℹ️ About StudyMate AI")
    st.markdown("""
    **Project:** GenAI-inspired AI-Powered Study Assistant / Educational Chatbot

    **How it works**
    1. Pandas and NumPy load and process the student performance CSV.
    2. Scikit-learn trains a Random Forest regression model to estimate three subject scores.
    3. A local intent-based chatbot responds to common study and dataset questions.
    4. Rule-based recommendation logic creates practical subject-wise study suggestions.
    5. Streamlit provides the interactive web interface; Plotly, Matplotlib and Seaborn provide charts.

    **No external AI service is used.** No API key or internet connection is required after dependencies are installed.

    **Dataset limitation:** The CSV has 1,000 rows and eight fields. It does not contain study hours, attendance, learning preferences, past study plans, or text documents. The app therefore cannot make evidence-based recommendations about those missing factors.

    **Deep learning note:** TensorFlow/Keras is not included in the default installation because this small tabular dataset is well suited to Scikit-learn. Adding TensorFlow would make setup much larger without a clear benefit for this project.
    """)
    st.subheader("Model evaluation")
    st.write(f"Mean Absolute Error: **{metrics['mae']:.2f} marks**")
    st.write(f"R² score: **{metrics['r2']:.3f}**")
    st.caption("Use this project as an educational prototype, not as a high-stakes student assessment tool.")
