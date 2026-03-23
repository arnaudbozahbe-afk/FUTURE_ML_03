import re
import zipfile
from pathlib import Path
from collections import Counter
import random

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer # type: ignore
from sklearn.metrics.pairwise import cosine_similarity # type: ignore

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

ROLE_PATTERNS = {
    "Data Analyst": r"data analyst",
    "Business Analyst": r"business analyst",
    "Software Engineer": r"software engineer",
    "DevOps Engineer": r"devops",
    "Project Manager": r"project manager",
    "IT Support": r"it support|help desk",
    "Java Developer": r"java developer",
}

SKILL_LEXICON = {
    "python","r","sql","excel","tableau","power bi","statistics","data analysis","data visualization",
    "machine learning","pandas","numpy","scikit-learn","tensorflow","pytorch","etl","dashboard",
    "business analysis","requirements gathering","stakeholder management","process improvement","documentation",
    "jira","agile","scrum","project management","risk management","budgeting","roadmap","planning",
    "java","spring","spring boot","hibernate","microservices","rest api","api","git","github",
    "javascript","typescript","react","angular","node.js","html","css","docker","kubernetes",
    "aws","azure","gcp","ci/cd","jenkins","linux","terraform","ansible","monitoring","prometheus",
    "networking","windows","active directory","troubleshooting","technical support","customer support",
    "incident management","ticketing","service desk","security","cloud","database","mysql","postgresql",
    "communication","leadership","problem solving","testing","unit testing"
}

ROLE_HINTS = {
    "Data Analyst": ["sql","excel","tableau","power bi","statistics","python","data visualization","dashboard","pandas"],
    "Business Analyst": ["business analysis","requirements gathering","stakeholder management","documentation","jira","agile","sql","process improvement"],
    "Software Engineer": ["python","java","javascript","git","api","database","testing","problem solving"],
    "DevOps Engineer": ["docker","kubernetes","aws","azure","linux","terraform","jenkins","ci/cd","monitoring"],
    "Project Manager": ["project management","agile","scrum","planning","risk management","budgeting","leadership","communication"],
    "IT Support": ["technical support","troubleshooting","windows","networking","active directory","ticketing","incident management","customer support"],
    "Java Developer": ["java","spring","spring boot","hibernate","rest api","microservices","sql","git"]
}

NAMES = [
    "Alex Morgan","Priya Nair","David Kim","Fatima Hassan","Brian Ochieng","Lina Chen","Samuel Reed",
    "Grace Mutesi","John Kamau","Amina Yusuf","Daniel Lopez","Esther Mensah","Kevin Patel","Maria Silva",
    "Irene Uwase","Jean Bosco","Nadine Uwimana","Patrick Okello","Sonia Das","Michael Brown","Anita Rao",
    "Victor Asare","Claire Mbabazi","Eric Johnson","Rose Tendo","Yvan Nshimiyimana","Alice Mirembe","Joel Otieno",
    "Martha Njeri","Dennis Kato","Sarah Williams","Paul Ndayisaba","Linda Achieng","Nathan Gikunda","Chantal Uwimana",
    "Emmanuel Tchana","Nancy Wanjiku","Samuel Boateng","Rachel Nyambura","Chris Dlamini","Joyce Namusoke"
]

DEGREES = [
    "Bachelor of Science in Computer Science",
    "Bachelor of Science in Information Systems",
    "Bachelor of Business Administration",
    "Master of Science in Data Science",
    "Master of Science in Software Engineering",
    "Bachelor of Engineering in Information Technology",
]


def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills(text: str):
    text = preprocess_text(text)
    found = []
    for skill in sorted(SKILL_LEXICON, key=len, reverse=True):
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, text):
            found.append(skill)
    return sorted(set(found))


def extract_years_experience(text: str) -> float:
    text = preprocess_text(text)
    matches = re.findall(r"(\d+)\+?\s+years?", text)
    if matches:
        return float(max(map(int, matches)))
    seniority_hits = len(re.findall(r"senior|lead|principal|manager", text))
    if seniority_hits >= 2:
        return 6.0
    if seniority_hits == 1:
        return 4.0
    return 2.0


def education_level(text: str) -> int:
    text = preprocess_text(text)
    if re.search(r"ph\.?d|doctorate", text):
        return 4
    if re.search(r"master|msc|m\.s\.|mba", text):
        return 3
    if re.search(r"bachelor|bsc|b\.s\.|undergraduate", text):
        return 2
    if re.search(r"diploma|associate", text):
        return 1
    return 0


def load_monster_jobs(zip_path: str | Path) -> pd.DataFrame:
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, 'r') as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    df = df[[c for c in df.columns if c in [
        'job_title','job_description','location','organization','sector','salary','uniq_id'
    ]]].copy()
    df['job_title'] = df['job_title'].fillna('')
    df['job_description'] = df['job_description'].fillna('')
    df['location'] = df.get('location', '').fillna('') if 'location' in df.columns else ''
    return df


def build_role_profiles(jobs_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role, pattern in ROLE_PATTERNS.items():
        subset = jobs_df[jobs_df['job_title'].str.contains(pattern, case=False, na=False)].copy()
        if subset.empty:
            continue
        subset['desc_len'] = subset['job_description'].str.len()
        subset = subset.sort_values('desc_len', ascending=False).head(60)
        combined_desc = ' '.join(subset['job_description'].astype(str).tolist())
        extracted = extract_skills(combined_desc)
        counts = Counter()
        combined_lower = preprocess_text(combined_desc)
        for skill in extracted:
            counts[skill] = len(re.findall(r'(?<!\w)' + re.escape(skill) + r'(?!\w)', combined_lower))
        ranked_skills = [s for s,_ in counts.most_common(12)]
        # ensure some role hints survive even if not frequent enough
        for hint in ROLE_HINTS.get(role, []):
            if hint not in ranked_skills and hint in extracted:
                ranked_skills.append(hint)
        ranked_skills = ranked_skills[:12]
        years = []
        for txt in subset['job_description'].head(30):
            ys = re.findall(r"(\d+)\+?\s+years?", preprocess_text(txt))
            years.extend([int(y) for y in ys])
        required_years = float(np.median(years)) if years else 3.0
        edu_vals = [education_level(t) for t in subset['job_description'].head(30)]
        req_edu = int(round(np.median(edu_vals))) if any(edu_vals) else 2
        rows.append({
            'role': role,
            'num_jobs_used': len(subset),
            'sample_job_titles': ' | '.join(subset['job_title'].head(5).tolist()),
            'job_description': combined_desc[:35000],
            'required_skills': ', '.join(ranked_skills),
            'required_years': required_years,
            'required_education_level': req_edu,
        })
    return pd.DataFrame(rows).sort_values('role').reset_index(drop=True)


def generate_sample_resumes(role_profiles: pd.DataFrame, n_per_role: int = 7) -> pd.DataFrame:
    rows = []
    name_pool = NAMES.copy()
    random.shuffle(name_pool)
    degrees = DEGREES
    for _, row in role_profiles.iterrows():
        role = row['role']
        core_skills = [s.strip() for s in row['required_skills'].split(',') if s.strip()]
        for i in range(n_per_role):
            if not name_pool:
                name_pool = NAMES.copy(); random.shuffle(name_pool)
            name = name_pool.pop()
            years = max(1, int(round(np.random.normal(loc=row['required_years'], scale=1.5))))
            edu = random.choice(degrees if i % 3 else degrees[2:])
            matched_n = max(3, min(len(core_skills), np.random.randint(4, min(9, len(core_skills)+1))))
            matched = random.sample(core_skills, matched_n)
            extras = random.sample(sorted(SKILL_LEXICON - set(matched)), k=4)
            if i >= n_per_role - 2:
                # harder borderline candidates
                matched = matched[:max(3, matched_n - 2)]
            current_title = role if i % 2 == 0 else f"Senior {role}" if years >= 5 else f"Junior {role}"
            resume_text = f"""
            {name}
            Professional Summary:
            Results-driven {current_title} with {years} years of experience delivering business value across cross-functional teams.
            Strong background in {', '.join(matched[:4])}. Experienced in stakeholder communication, problem solving, and continuous improvement.

            Core Skills:
            {', '.join(matched + extras)}

            Experience:
            Worked on enterprise projects involving {', '.join(matched[:5])}. Built reports, automated workflows, supported delivery teams,
            improved operational quality, and collaborated with product owners and technical teams to meet project goals.

            Education:
            {edu}

            Achievements:
            - Delivered measurable improvements in productivity and service quality.
            - Supported dashboards, documentation, and project execution with a strong focus on outcomes.
            - Used tools such as {', '.join((matched + extras)[:6])} in real project environments.
            """
            rows.append({
                'candidate_name': name,
                'target_background': role,
                'resume_text': re.sub(r'\s+', ' ', resume_text).strip()
            })
    # add a few deliberately mismatched profiles
    mismatch_roles = ['Marketing Specialist','Graphic Designer','Finance Officer','HR Coordinator']
    mismatch_skills = [
        ['seo','content creation','communication','excel'],
        ['adobe photoshop','branding','html','css'],
        ['budgeting','excel','reporting','communication'],
        ['recruitment','documentation','communication','stakeholder management']
    ]
    for role, skills in zip(mismatch_roles, mismatch_skills):
        for _ in range(2):
            name = name_pool.pop() if name_pool else random.choice(NAMES)
            years = random.randint(1,6)
            txt = f"{name} professional summary: {role} with {years} years of experience in {', '.join(skills)}. Education: Bachelor degree. Experience includes coordination, reporting and teamwork."
            rows.append({'candidate_name': name, 'target_background': role, 'resume_text': txt})
    return pd.DataFrame(rows)


def score_resumes(resumes_df: pd.DataFrame, role_profile: pd.Series) -> pd.DataFrame:
    resumes = resumes_df.copy()
    required_skills = [s.strip() for s in str(role_profile['required_skills']).split(',') if s.strip()]
    job_desc = preprocess_text(role_profile['job_description'])
    vectorizer = TfidfVectorizer(stop_words='english', max_features=12000, ngram_range=(1,2), min_df=1, sublinear_tf=True)
    corpus = [job_desc] + resumes['resume_text'].fillna('').astype(str).map(preprocess_text).tolist()
    X = vectorizer.fit_transform(corpus)
    sims = cosine_similarity(X[1:], X[0]).ravel()

    scores = []
    for i, rec in resumes.iterrows():
        text = preprocess_text(rec['resume_text'])
        resume_skills = extract_skills(text)
        overlap = sorted(set(resume_skills).intersection(required_skills))
        missing = [s for s in required_skills if s not in overlap]
        skill_score = 100 * (len(overlap) / max(1, len(required_skills)))
        sim_score = 100 * min(1.0, float(sims[i]) * 3.0)
        years = extract_years_experience(text)
        exp_score = 100 * min(1.0, years / max(1.0, float(role_profile['required_years'])))
        edu = education_level(text)
        edu_score = 100 * min(1.0, edu / max(1, int(role_profile['required_education_level'])))
        final_score = 0.45 * skill_score + 0.35 * sim_score + 0.12 * exp_score + 0.08 * edu_score
        scores.append({
            'candidate_name': rec.get('candidate_name', f'Candidate {i+1}'),
            'background': rec.get('target_background', 'Unknown'),
            'similarity_score': round(sim_score, 2),
            'skill_match_score': round(skill_score, 2),
            'experience_score': round(exp_score, 2),
            'education_score': round(edu_score, 2),
            'matched_skills': ', '.join(overlap),
            'missing_skills': ', '.join(missing[:8]),
            'resume_skills_count': len(resume_skills),
            'required_skills_count': len(required_skills),
            'experience_years_est': years,
            'final_score': round(final_score, 2),
        })
    out = pd.DataFrame(scores).sort_values('final_score', ascending=False).reset_index(drop=True)
    out['rank'] = np.arange(1, len(out)+1)
    out['recommendation'] = np.select(
        [out['final_score'] >= 70, out['final_score'] >= 50],
        ['Highly Recommended', 'Potential Fit'],
        default='Needs Review'
    )
    return out[['rank','candidate_name','background','final_score','recommendation','similarity_score','skill_match_score','experience_score','education_score','matched_skills','missing_skills','experience_years_est']]
