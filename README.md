# StudyMate AI — AI-Powered Study Assistant

A local Streamlit web app built around your `StudentsPerformance.csv` dataset.

## Features
- Student performance dashboard and charts
- Local educational chatbot (no ChatGPT/Gemini/API key)
- Random Forest regression to estimate Math, Reading and Writing scores
- Subject-wise study recommendations
- Dataset explorer, filters, correlation heatmap and CSV downloads
- Model evaluation using MAE and R²

## Requirements
- Windows 10/11
- Python 3.10–3.12 recommended
- VS Code (recommended)

## Run in VS Code (Windows PowerShell)

1. Extract the ZIP file.
2. Open the extracted `ai_study_assistant` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   ```

   If `py -3.11` is unavailable, use `python -m venv .venv`.

5. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this once in the current terminal:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

6. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Start the app:

   ```powershell
   streamlit run app.py
   ```

8. Streamlit will show a local URL, normally `http://localhost:8501`. Open it in your browser.

## Upload to GitHub and deploy as a web app

1. Create a new, empty repository on GitHub. Do not initialize it with a README or other files.
2. In VS Code, open the project folder and choose **Terminal → New Terminal**. Run:

   ```powershell
   git init
   git add .
   git commit -m "Add StudyMate AI app"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```

   Replace the remote URL with the one shown on your GitHub repository page. The `.gitignore`
   excludes local virtual environments and Streamlit secrets; make sure you are comfortable
   sharing the dataset before pushing, especially if you make the repository public.

3. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
4. Choose **Create app**, select your repository and the `main` branch, and set the app file
   to `app.py`. Deploy it. Streamlit installs the packages listed in `requirements.txt`.
5. Once deployment finishes, Streamlit will give you a shareable web address. Keep
   `data/StudentsPerformance.csv` in the repository at that path because the app loads it
   when it starts.

To publish later changes, run `git add .`, `git commit -m "Describe your changes"`, and
`git push`. Streamlit Community Cloud redeploys when the connected branch is updated.

## Important
- Run commands from the project folder that contains `app.py` and `requirements.txt`.
- Keep `data/StudentsPerformance.csv` in its folder.
- The app trains its Random Forest model locally when it starts.
- No external AI model, API key, or paid service is used.
- After installing packages, the app itself can run offline.

## Dataset and model limitations
The supplied CSV has 1,000 records and these eight columns: gender, race/ethnicity, parental level of education, lunch, test preparation course, math score, reading score, writing score. It has no study-hours, attendance, or learning-history fields. Predictions are estimates based only on available profile fields; they are not guaranteed marks and should not be used for high-stakes decisions.

## Technology choices
Pandas, NumPy, Scikit-learn, Streamlit, Plotly, Matplotlib and Seaborn are included. TensorFlow/Keras is intentionally not a default dependency: Random Forest is a more practical fit for this small tabular dataset and avoids a very large installation.
