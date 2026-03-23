
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from resume_screening_utils import score_resumes

st.set_page_config(page_title="Resume Screening Dashboard", page_icon="📄", layout="wide")

BASE = Path(__file__).resolve().parent
ROLE_PROFILES = pd.read_csv(BASE / "role_profiles.csv")
SAMPLE_RESUMES = pd.read_csv(BASE / "sample_resumes.csv")

st.title("📄 Resume / Candidate Screening Dashboard")
st.caption("Explainable candidate ranking using real Monster job descriptions and a recruiter-friendly Streamlit interface.")

with st.sidebar:
    st.header("Configuration")
    role = st.selectbox("Select a target role", ROLE_PROFILES["role"].tolist())
    data_source = st.radio("Resume source", ["Use demo resumes", "Upload CSV resumes", "Paste one resume"])
    st.markdown("---")
    st.markdown("**Expected CSV columns for upload:** `candidate_name`, `resume_text`")

selected_profile = ROLE_PROFILES.loc[ROLE_PROFILES["role"] == role].iloc[0]
required_skills = [s.strip() for s in selected_profile["required_skills"].split(",") if s.strip()]

col1, col2 = st.columns([1.2, 1])
with col1:
    st.subheader(f"Target role: {role}")
    st.write(f"**Estimated experience requirement:** {selected_profile['required_years']:.1f} years")
    st.write("**Required skills**")
    st.write(", ".join(required_skills))
with col2:
    st.subheader("Sample job titles used to build this role profile")
    for item in str(selected_profile["sample_job_titles"]).split(" | ")[:5]:
        st.write(f"- {item}")

resume_df = None

if data_source == "Use demo resumes":
    resume_df = SAMPLE_RESUMES.copy()
    st.success(f"Loaded {len(resume_df)} demo resumes.")
elif data_source == "Upload CSV resumes":
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is not None:
        resume_df = pd.read_csv(uploaded)
        missing = [c for c in ["candidate_name", "resume_text"] if c not in resume_df.columns]
        if missing:
            st.error(f"Your CSV is missing these columns: {missing}")
            resume_df = None
        else:
            st.success(f"Loaded {len(resume_df)} uploaded resumes.")
else:
    candidate_name = st.text_input("Candidate name", value="Candidate 1")
    resume_text = st.text_area("Paste resume text", height=220)
    if resume_text.strip():
        resume_df = pd.DataFrame({"candidate_name": [candidate_name], "resume_text": [resume_text], "target_background": ["Custom"]})

if resume_df is not None and not resume_df.empty:
    results = score_resumes(resume_df, selected_profile)

    st.markdown("---")
    st.subheader("Dashboard Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidates screened", len(results))
    c2.metric("Top score", f"{results['final_score'].max():.1f}")
    c3.metric("Average score", f"{results['final_score'].mean():.1f}")
    c4.metric("Highly recommended", int((results["recommendation"] == "Highly Recommended").sum()))

    st.subheader("Ranked Candidates")
    st.dataframe(
        results[["rank", "candidate_name", "background", "final_score", "recommendation", "matched_skills", "missing_skills"]],
        use_container_width=True,
        hide_index=True,
    )

    top10 = results.head(10).copy()
    st.subheader("Top Candidates by Final Score")
    st.bar_chart(top10.set_index("candidate_name")["final_score"])

    st.subheader("Score Breakdown for Top 10")
    st.dataframe(
        top10[["candidate_name", "similarity_score", "skill_match_score", "experience_score", "education_score"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Most Common Missing Skills")
    missing = (
        results["missing_skills"].str.split(", ").explode().replace("", pd.NA).dropna().value_counts().head(10)
    )
    if not missing.empty:
        st.bar_chart(missing)
    else:
        st.info("No missing skills detected for the current selection.")

    st.subheader("Candidate Detail View")
    selected_name = st.selectbox("Inspect a candidate", results["candidate_name"].tolist())
    detail = results.loc[results["candidate_name"] == selected_name].iloc[0]
    d1, d2 = st.columns(2)
    with d1:
        st.write(f"**Final score:** {detail['final_score']}")
        st.write(f"**Recommendation:** {detail['recommendation']}")
        st.write(f"**Matched skills:** {detail['matched_skills']}")
    with d2:
        st.write(f"**Missing skills:** {detail['missing_skills']}")
        st.write(f"**Estimated experience:** {detail['experience_years_est']} years")

    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download screening results as CSV",
        data=csv_bytes,
        file_name=f"screening_results_{role.replace(' ', '_').lower()}.csv",
        mime="text/csv",
    )
else:
    st.info("Choose a resume source from the sidebar to start screening candidates.")
