# 📄 Resume Screening Dashboard — Task 3

> An interactive Streamlit dashboard that scores and ranks candidate resumes against real job descriptions using NLP similarity and a structured scoring engine — built as part of the **Future Interns ML Program (Task 3, 2026)**.

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NLP](https://img.shields.io/badge/NLP-TF--IDF-blueviolet?style=flat-square)]()
[![Future Interns](https://img.shields.io/badge/Future_Interns-ML_Task_3-green?style=flat-square)]()

---

## 📌 Overview

This project builds an end-to-end **AI-powered resume screening system** that automatically scores and ranks job candidates based on how well their profiles match a given job description. It leverages real job descriptions from Monster.com and a realistic demo resume pool to simulate authentic hiring scenarios.

---

## 📁 Project Structure

```
FUTURE_ML_03/
│
├── Task3_Resume_Screening_Streamlit.ipynb   # Practical notebook (English)
├── app.py                                   # Streamlit dashboard — main entry point
├── resume_screening_utils.py                # Reusable scoring & matching logic
├── role_profiles.csv                        # Role profiles built from Monster dataset
├── sample_resumes.csv                       # Realistic demo resume pool
├── screening_results_Data_Analyst.csv       # Sample screening output (Data Analyst role)
├── monster_com-job_sample.csv.zip           # Monster.com job descriptions dataset
├── requirements.txt                         # All Python dependencies
└── README.md
```

---

## 🔍 Dataset

| File | Description |
|---|---|
| `monster_com-job_sample.csv.zip` | Real job descriptions scraped from Monster.com |
| `role_profiles.csv` | Pre-built role profiles derived from Monster job data |
| `sample_resumes.csv` | Realistic demo resume pool for testing and screening |
| `screening_results_Data_Analyst.csv` | Example output — ranked candidates for a Data Analyst role |

> The task allows simulated resumes and custom job descriptions when they reflect real hiring scenarios — this project uses **real job descriptions** plus a **realistic demo resume pool** to stay grounded in actual hiring contexts.

---

## ⚙️ Features

- 🔍 Paste a **custom job description** or select a pre-built role profile
- 📊 Automatically **score and rank candidates** from the resume pool
- 🧠 NLP-based similarity (TF-IDF cosine) + structured skill matching
- 📈 Visual ranking dashboard with per-candidate score breakdown
- 💼 Built on **real Monster.com job descriptions** for realistic role profiles
- 🔧 Modular scoring logic via `resume_screening_utils.py` (reusable outside the app)

---

## 🚀 Getting Started

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the Streamlit app
```bash
streamlit run app.py
```

### Or explore the notebook
```bash
jupyter notebook Task3_Resume_Screening_Streamlit.ipynb
```

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)

---

## 💡 Key Takeaways

- **Real job descriptions** (Monster.com) produce far more meaningful role profiles than synthetic data
- **TF-IDF cosine similarity** is an efficient and interpretable baseline for resume-to-job matching
- **Streamlit** enables rapid deployment of ML pipelines as interactive tools without frontend expertise
- Modular design (`resume_screening_utils.py`) makes the scoring logic reusable and easy to extend
