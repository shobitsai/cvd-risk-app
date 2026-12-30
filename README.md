# CVD Risk Decision Support

A web app around your calibrated XGBoost model: enter a patient in several ways, confirm the values,
then get a score, an explanation and a report. Student prototype, not a diagnostic device.

## Start it

1. Double-click `start.bat`. The first run installs packages; later runs start quickly.
2. Open http://localhost:8000 if the browser does not open by itself.

Needs Python 3.12 or newer. Node.js is only needed if you change the interface.
The first start creates `backend/.env` for you. That file and the patient database are never uploaded to GitHub.

## Add Gemini (optional)

1. Revoke the old key that was in the Colab notebook, and create a new one at https://aistudio.google.com/app/apikey
2. Open `backend/.env` in Notepad and paste the new key after `GEMINI_API_KEY=`
3. Restart the app.

| | Without a key | With a key |
|---|---|---|
| Notes and text PDFs | Built-in reader (common phrasings) | Gemini, then checked in code |
| Photos and scanned PDFs | Not available | Gemini |
| Report | Built-in writer | Gemini, rejected if it contradicts the model |

## Ways to enter a patient

- **Note**: type or paste free text
- **Dictate**: speak the note (Chrome or Edge)
- **Upload**: PDF, photo or text file
- **Form**: type values directly
- **Many patients**: CSV with up to 1,000 rows

The first four fill the same sheet and can be mixed. If two sources disagree, the doctor chooses.
Missing values stay empty; nothing is guessed.

## Swap in a new model

Replace the files in `backend/models` with the `app_model` folder that the research notebook produces, then restart.
The model must use the same 13 features. Review `UNRELIABLE` and `UNDERSTATED` in `backend/app/risk.py`, since they
describe the current model, and update the expected scores in `backend/tests/test_app.py`.

## Project layout

| File | Job |
|---|---|
| `backend/app/main.py` | API routes |
| `backend/app/fields.py` | The 11 inputs and their allowed ranges |
| `backend/app/extract.py` | Reads notes, PDFs and photos |
| `backend/app/risk.py` | Score, TreeSHAP explanation, warnings, what-if |
| `backend/app/report.py` | Writes the report and checks Gemini's draft |
| `backend/app/store.py` | SQLite database (`backend/cvd.db`) |
| `frontend/src/` | React interface |

After changing the interface: `cd frontend`, `npm install`, `npm run build`.
To run the tests, from `backend`: `%USERPROFILE%\.cvd-risk-app\venv\Scripts\python -m pytest`

## Known limits

- The score is the likelihood that disease is present now, not a 10-year risk.
- The model gives smoking, alcohol and glucose almost no weight, because the training data does not show their harm.
  They are never given as reasons, and patients who have them get a warning that risk may be understated.
- There is no login yet. Run it only on your own computer and use made-up patients.

## Research: model and explainable AI comparison

`research/CVD_Research_Colab.ipynb` trains and compares 12 models, then compares explanation methods. Upload it to
Google Colab and run it from top to bottom; everything is saved to `cvd_risk_project/research_results` in your Drive.
`research/results/` holds the full Colab run used for the paper: `results.md`, tables (CSV and LaTeX) and figures (PNG and PDF).
`research/cvd_experiments.py` is the same script for running outside Colab.

## Research: LLM reliability test

`research/LLM_Reliability_Colab.ipynb` measures how well Gemini reads notes and writes reports, using copies of the app's
own code. It needs a Gemini key in Colab's Secrets. `research/llm_test/notes.txt` holds the 130 made-up notes with their
correct answers. If `backend/app` changes, the copies inside the notebook must be updated too.

`research/results_llm/` holds the Gemini run of 30 December 2026 (`answers.jsonl`) and its tables and figures. To score it again
without using Gemini: `python research/llm_test/llm_eval.py --app backend --out research/results_llm --stage score`.
`app_as_tested` is the app code used in that run. `wording_tuning.txt` was used to improve the checks, `wording_final.txt` only to test them.
The report checker and the hidden-instruction warning are partial safety nets: the doctor must still check values and reports.
