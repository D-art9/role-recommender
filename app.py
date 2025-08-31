import streamlit as st
import pandas as pd
import sqlite3
import os
import docx2txt
import PyPDF2
from sentence_transformers import SentenceTransformer, util
from datetime import date

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(
    page_title="Role Recommender",
    layout="wide",
    page_icon="🚀"
)

# ---------------------------------------------------
# Custom CSS
# ---------------------------------------------------
st.markdown("""
<style>
/* Gradient header */
h1 {
    background: linear-gradient(90deg, #ff7e5f, #feb47b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Cards */
.card {
    padding:15px;
    border-radius:15px;
    border:1px solid #ddd;
    box-shadow: 3px 3px 15px rgba(0,0,0,0.1);
    margin-bottom:15px;
    transition: transform 0.2s, box-shadow 0.2s;
    background-color: #ffffffcc;
}
.card:hover {
    transform: translateY(-5px);
    box-shadow: 5px 5px 20px rgba(0,0,0,0.2);
}

/* Badge colors */
.badge-green {background-color: #28a745; color:white; padding:5px 10px; border-radius:8px;}
.badge-orange {background-color: #fd7e14; color:white; padding:5px 10px; border-radius:8px;}
.badge-red {background-color: #dc3545; color:white; padding:5px 10px; border-radius:8px;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Role Recommendation", "About"])

# ⚖️ Sidebar sliders for weights
st.sidebar.subheader("⚖️ Adjust Weights")
w_skills = st.sidebar.slider("Skills Weight", 0.0, 1.0, 0.7)
w_edu = st.sidebar.slider("Education Weight", 0.0, 1.0, 0.2)
w_soft = st.sidebar.slider("Soft Skills Weight", 0.0, 1.0, 0.1)

# Normalize weights so they always sum to 1
total_w = w_skills + w_edu + w_soft
if total_w == 0:
    weights = {"skills": 0.7, "education": 0.2, "soft": 0.1}  # fallback default
else:
    weights = {
        "skills": w_skills / total_w,
        "education": w_edu / total_w,
        "soft": w_soft / total_w
    }

# ---------------------------------------------------
# Helpers
# ---------------------------------------------------
def render_card(title, subtitle="", match=0, skills=0, edu=0, soft=0):
    if match >= 0.7:
        badge_class = "badge-green"
    elif match >= 0.4:
        badge_class = "badge-orange"
    else:
        badge_class = "badge-red"

    st.markdown(f"""
    <div class="card">
        <h4>{title}</h4>
        <p style='margin:5px 0; color:#555'>{subtitle}</p>
        <span class="{badge_class}">Final Match: {round(match*100)}%</span>
        <ul style="color:#333; margin-top:10px;">
            <li><b>Skills:</b> {round(skills*100)}%</li>
            <li><b>Education:</b> {round(edu*100)}%</li>
            <li><b>Soft Skills:</b> {round(soft*100)}%</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

def extract_text_from_resume(file_path):
    """Extract raw text from PDF or DOCX resume."""
    if file_path.name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    elif file_path.name.endswith(".docx"):
        return docx2txt.process(file_path)
    else:
        return ""

def recommend_roles_weighted(resume_text, roles_df, model, weights=None, top_n=5):
    if weights is None:
        weights = {"skills": 0.7, "education": 0.2, "soft": 0.1}

    cols = [c.lower().strip().replace(" ", "_").replace("-", "_").replace("/", "_") for c in roles_df.columns]
    col_map = {
        "title": next((c for c in cols if "title" in c), None),
        "skills": next((c for c in cols if "skill" in c and "soft" not in c), None),
        "soft": next((c for c in cols if "soft" in c), None),
        "education": next((c for c in cols if "education" in c or "background" in c), None),
        "description": next((c for c in cols if "desc" in c), None),
    }

    results = []
    for idx, row in roles_df.iterrows():
        job_title = row.get(col_map["title"], f"Role_{idx}") if col_map["title"] else f"Role_{idx}"
        skills = str(row.get(col_map["skills"], "")) if col_map["skills"] else ""
        soft_skills = str(row.get(col_map["soft"], "")) if col_map["soft"] else ""
        education = str(row.get(col_map["education"], "")) if col_map["education"] else ""
        description = str(row.get(col_map["description"], "")) if col_map["description"] else ""

        skills_sim = util.pytorch_cos_sim(model.encode(resume_text, convert_to_tensor=True),
                                          model.encode(skills, convert_to_tensor=True)).item() if skills else 0
        edu_sim = util.pytorch_cos_sim(model.encode(resume_text, convert_to_tensor=True),
                                       model.encode(education, convert_to_tensor=True)).item() if education else 0
        soft_sim = util.pytorch_cos_sim(model.encode(resume_text, convert_to_tensor=True),
                                        model.encode(soft_skills, convert_to_tensor=True)).item() if soft_skills else 0

        final_score = (skills_sim * weights["skills"] +
                       edu_sim * weights["education"] +
                       soft_sim * weights["soft"])

        results.append({
            "Job Title": job_title,
            "Final Score": final_score,
            "Skills Similarity": skills_sim,
            "Education Similarity": edu_sim,
            "Soft Skills Similarity": soft_sim,
            "Description": description
        })

    results_df = pd.DataFrame(results).sort_values(by="Final Score", ascending=False).head(top_n)
    return results_df

# ---------------------------------------------------
# Load Roles DB (auto-create from CSV if missing)
# ---------------------------------------------------
roles_df = None
if os.path.exists("roles.db"):
    conn = sqlite3.connect("roles.db")
    roles_df = pd.read_sql("SELECT * FROM job_roles", conn)
    conn.close()

    if roles_df.empty:
        st.error("⚠️ roles.db exists but contains no roles. Please check your job roles CSV.")
        roles_df = None
else:
    if os.path.exists("job_roles_detailed.csv"):
        roles_df = pd.read_csv("job_roles_detailed.csv")
        roles_df.columns = (
            roles_df.columns
            .str.strip()
            .str.lower()
            .str.replace(r'[\s/-]+', '_', regex=True)
        )
        conn = sqlite3.connect("roles.db")
        roles_df.to_sql("job_roles", conn, if_exists="replace", index=False)
        conn.close()
        st.success("✅ roles.db created automatically from job_roles_detailed.csv")
    else:
        st.error("⚠️ Neither roles.db nor job_roles_detailed.csv found. Please add one to the folder.")

# ---------------------------------------------------
# Cache Model
# ---------------------------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# ---------------------------------------------------
# Pages
# ---------------------------------------------------
if page == "Home":
    st.markdown("<h1 style='text-align:center;'>🚀 Role Recommendation System</h1>", unsafe_allow_html=True)
    st.write("---")
    st.markdown("""
    Welcome to the **AI-powered Role Recommendation System**! 🎯  

    This app helps you discover the **best-fit career roles** by analyzing your **resume** and comparing it against a database of job roles using **advanced AI language models**.  

    ⚠️ **Note:** Currently, this system is designed to analyze **technical roles only** (Software, Data, AI, ML, Web, etc.).  

    ---
    ### 🔍 How It Works
    1. 📂 Upload your resume (PDF/DOCX).  
    2. 🧠 The app reads your resume and pulls out **skills, education, and soft skills**.  
    3. 🤖 We use **AI sentence embeddings (SBERT)** — this is like turning your text into special number codes that capture meaning, not just words.  
    4. ⚖️ These numbers are compared with job role descriptions to see how **close** they are in meaning.  
    5. 🎯 We calculate a **weighted score**:  
       - Skills = most important  
       - Education = medium importance  
       - Soft Skills = least importance  
    6. 📊 The app shows you your **top recommended roles**, with a detailed breakdown.  

    ---
    ### ✨ Features
    - ✅ Upload resumes in PDF or DOCX format  
    - ✅ AI-powered semantic role matching (not just keyword matching)  
    - ✅ Weighted scoring system for fairer results  
    - ✅ Interactive role cards with detailed breakdown  

    ---
    ### 🛠 Future Roadmap
    - 📊 Personalized dashboards with career insights  
    - 📧 Job alerts matched to your profile  
    - 🧑‍💻 Real-time role filtering & analytics  
    - 🌐 Integration with job portals  

    ---
    ⚡ **Tech in Simple Words:**  
    Think of it like this — instead of the app just **looking for keywords** (like "Python" or "Java"), it **understands the meaning** of your resume sentences and compares them to job roles. That’s why it can match even if the words don’t exactly match, but the meaning is similar.  
    """)

elif page == "Role Recommendation":
    st.subheader("🎯 Role Recommendation")
    uploaded_resume = st.file_uploader("Upload Resume (PDF/DOCX)", type=["pdf","docx"])

    if uploaded_resume and st.button("Get Recommended Roles") and roles_df is not None:
        resume_text = extract_text_from_resume(uploaded_resume)

        if not resume_text.strip():
            st.error("⚠️ Could not extract text from the uploaded resume. Please try another file.")
            st.stop()

        top_roles = recommend_roles_weighted(resume_text, roles_df, model, weights=weights, top_n=5)

        st.markdown("### 🔝 Top Recommended Roles")
        cols = st.columns(2)
        for i, row in top_roles.iterrows():
            with cols[i % 2]:
                render_card(
                    row["Job Title"],
                    subtitle=row["Description"],
                    match=row["Final Score"],
                    skills=row["Skills Similarity"],
                    edu=row["Education Similarity"],
                    soft=row["Soft Skills Similarity"]
                )

        today = date.today().strftime("%Y-%m-%d")
        st.download_button(
            "📥 Download Results as CSV",
            top_roles.to_csv(index=False).encode("utf-8"),
            f"recommended_roles_{today}.csv",
            "text/csv"
        )

elif page == "About":
    st.subheader("ℹ️ About This App")

    col1, col2 = st.columns([1, 3])
    with col1:
        if os.path.exists("profile.png"):  
            st.image("profile.png", width=150, caption="Devang Aswani")
        else:
            st.warning("⚠️ profile.png not found in app folder.")

    with col2:
        st.markdown("""
        **Purpose:**  
        🚀 Helping students and professionals discover the best-fit roles based on resume analysis.

        **Features:**  
        - 🎯 Role Recommendation (SBERT + Weighted Matching)  
        - 📄 Resume parsing  

        **Tech Stack:**  
        Python, Streamlit, SQLite, Sentence-BERT  

        **Developer:**  
        **Devang Aswani**, BTech CSE @ Manipal University Jaipur  
        [LinkedIn](https://www.linkedin.com/in/devang-aswani-847535300/) | [GitHub](https://github.com/devangaswani09)  

        **Quote:**  
        *"Helping tech enthusiasts find the perfect career path, one recommendation at a time."*
        """)

