# Resume Screening Dashboard — Task 3

This project contains:

- `Task3_Resume_Screening_Streamlit.ipynb` — the practical notebook in English
- `app.py` — Streamlit dashboard
- `resume_screening_utils.py` — reusable scoring logic
- `role_profiles.csv` — role profiles built from the Monster job dataset
- `sample_resumes.csv` — realistic demo resume pool
- `requirements.txt` — dependencies

## Run the Streamlit app

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset used

- `monster_com-job_sample.csv.zip` for real job descriptions

The task page allows simulated resumes and custom job descriptions when they reflect real hiring scenarios, so this project uses real job descriptions plus a realistic demo resume pool.
