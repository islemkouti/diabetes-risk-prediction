# Diabetes classification with two Streamlit interfaces

**Authors** — Islem Kouti and Wafa Jlassi

This university project demonstrates how laboratory measurements affect a model's ability to classify the diabetes label in a dataset. The two French-language applications share the same exported models, calibrated scores and explanations.

**Use fictional profiles only.** These models have no independent clinical validation. They cannot confirm or rule out diabetes or predict its future onset. Do not use the results to make healthcare decisions.

## Existing deployments

Both services await synchronization with this integrated repository. Their current screens and behavior may differ from this checkout.

- [Public questionnaire](https://diabetes-app-iiokqqdlla-ew.a.run.app/)
- [Scientific application](https://diabetes-risk-prediction-cioxqbly4q-ew.a.run.app)

## Choose an interface

The public questionnaire supports ages 18–80. It calculates BMI from height and decimal weight, accepts glucose in g/L or mg/dL and requests both measurements for scenario A. With incomplete labs, choose “Non” to use B. The result includes the calibrated score, a rounded illustration, optional technical details and the three strongest nonzero contributions when available. The illustration shows the model score rather than an observed clinical frequency. Edit or restart to change the profile. The app holds answers in session state. Production logging and retention have not been audited.

The scientific interface accepts BMI directly. Choose A, B or a side-by-side comparison. Teal bars show scores and orange lines mark experimental thresholds. Explore local SHAP charts and values, out-of-fold metrics, confusion matrices, age disparities and global SHAP rankings.

## Data and methods

The source CSV contains 100,000 records. The cleaned file contains 96,128 records with a binary diabetes label. Both scenarios use age, BMI, hypertension, heart disease, smoking history and gender. A adds HbA1c and blood glucose. Gender categories are limited to Female and Male. Smoking history maps “never” to 0 and everything else, including unknown, to 1. An unknown response does not establish that someone smokes.

| Scenario | Exported classifier | Experimental threshold |
| --- | --- | ---: |
| A, with both laboratory values | Random Forest | `0.1770835239259069` |
| B, without laboratory values | Gradient Boosting | `0.06608347424615926` |

Five-fold stratified grouped cross-validation keeps records with identical scenario B inputs in the same fold for both scenarios. These groups represent matching profiles, not verified patient identities. The corrected models use class and age weighting (`class_age`). The export procedure fits a logistic calibrator to logits of clipped out-of-fold scores and targets 85% internal recall when choosing thresholds. Inference clips raw probabilities to [0.000001, 0.999999], applies the logit and runs the saved calibrator. A calibrated probability at or above the scenario threshold gives class 1.

The thresholds are experimental. Model selection and evaluation used the same dataset. Performance differs by age, especially without labs. In the saved grouped evaluation, B detected only 58 of 301 positive records in the group aged 30 or younger. This group includes minors. The scientific tables cover the full evaluation population, while the interfaces restrict input to adults. SHAP describes model behavior and cannot establish causation. Its units are raw probability for A and log-odds for B. Contributions do not represent changes in calibrated probability.

## Repository guide

| Path | Role |
| --- | --- |
| `app.py`, `app_scientific.py` | Public and scientific entry points |
| `src/input_validation.py` | Questionnaire normalization and supported ranges |
| `src/model_loader.py` | Runtime, SHA256, schema and export checks |
| `src/prediction.py`, `src/explainability.py` | Shared inference, classification and SHAP validation |
| `src/modeling.py`, `src/preprocessing.py` | Training and evaluation helpers |
| `models/corrected/` | Two trusted joblib exports and their manifest |
| `data/`, `notebooks/`, `results/` | Data, experiment history, reference predictions and scientific tables |
| `tests/` | unittest and Streamlit AppTest regressions |
| `Dockerfile`, `.dockerignore`, `.gcloudignore` | Shared image and deployment file selection |

Only load trusted exports. The loader checks each model against the repository manifest before deserialization.

## Local setup on Windows

Use **Python 3.14.4 exactly**. Run PowerShell from the repository root. The Windows launcher must resolve Python 3.14 to that patch release. Stop if the version check fails.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
if ((python -c "import platform; print(platform.python_version())") -ne "3.14.4") { throw "Install Python 3.14.4 first" }
python -m pip install -r requirements.txt
python -m pip check
```

Start each application in its own activated PowerShell terminal from the project root.

```powershell
python -m streamlit run app.py --server.port 8501
```

```powershell
python -m streamlit run app_scientific.py --server.port 8502
```

Open [the questionnaire](http://localhost:8501) or [the scientific interface](http://localhost:8502). Neither app needs retraining.

## Regression tests

Run from the full checkout with the same environment.

```powershell
python -m unittest discover -s tests -v
```

The suite checks both interfaces, model integrity, input handling, calibration outputs, thresholds and SHAP. It compares the shared predictor against 128 stratified reference rows per scenario and checks the exported pipelines and calibrators in batch on all 96,128 rows per scenario. These 192,256 batch comparisons measure reproducibility only. They provide no evidence of clinical validity or generalization to new populations.

For a visual check, compare A and B with the default scientific profile. Expect scores of 1.17% and 2.93%, with visible orange markers at 17.71% and 6.61%. AppTest checks chart specifications but cannot confirm browser rendering.

### Historical notebooks

The notebooks record successive experiments. The runtime dependencies alone do not provide the full notebook environment. See `requirements-dev.txt` for the development package list. A static review found calls to `get_cv().split(X, y)` in notebooks 03 and 05. The current splitter requires groups. To adapt those cells, derive groups from the same aligned data with `get_groups(df)` and pass them to `split`, as in notebook 06. Changing the folds can change historical results. Use the corresponding historical revision to reproduce earlier methods. Notebooks 11–12 concern earlier exports. See 17–18 for the corrected models and verification. Training notebooks can overwrite artifacts. The entire notebook sequence has not been rerun.

## One Docker image

Use a Docker host with Linux containers. Stop local Streamlit processes first if they occupy these ports.

```bash
docker build -t diabetes-dual:u7 .
docker run -d --name diabetes-public -p 127.0.0.1:8501:8080 diabetes-dual:u7
docker run -d --name diabetes-scientific -p 127.0.0.1:8502:8080 -e APP_ENTRYPOINT=app_scientific.py diabetes-dual:u7
```

The default `APP_ENTRYPOINT` is `app.py`. Only that filename and `app_scientific.py` are accepted. Streamlit listens on `0.0.0.0` using `PORT` (default 8080). The container uses Python 3.14.4, single-thread limits for OpenMP, OpenBLAS and MKL, headless mode and disabled Streamlit usage statistics.

### Manual verification in Cloud Shell (Bash)

Use the integrated checkout. Run the three Docker commands above first. These steps build and test locally on the Docker host without deploying any service. The source upload listing requires the Google Cloud CLI.

```bash
set -e
gcloud meta list-files-for-upload
for port in 8501 8502; do
  curl -fsS --retry 15 --retry-connrefused --retry-delay 2 "http://127.0.0.1:$port/_stcore/health"
done
for name in diabetes-public diabetes-scientific; do
  docker exec "$name" python -V
  docker exec "$name" python -m pip check
  docker exec "$name" python -c 'from src.model_loader import load_models; print(sorted(load_models()))'
  docker exec "$name" sh -c 'sha256sum models/corrected/* && find /app -type f | sort'
done
docker exec -i diabetes-public python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import platform
assert platform.python_version() == "3.14.4"
for pin in Path("requirements.txt").read_text().splitlines():
    package, expected = pin.split("==")
    assert version(package) == expected, package
required = {"app.py", "app_scientific.py", "requirements.txt",
            "models/corrected/model_A.joblib", "models/corrected/model_B.joblib",
            "models/corrected/model_metadata.json", "results/correction_weight_summary.csv",
            "results/correction_weight_age.csv", "results/corrected_shap_global.csv"}
required.update("src/" + name + ".py" for name in (
    "__init__", "modeling", "preprocessing", "model_loader", "prediction",
    "explainability", "input_validation"))
actual = {str(p) for p in Path(".").rglob("*") if p.is_file()}
assert actual == required, actual ^ required
PY
rc=0
docker run --rm -e APP_ENTRYPOINT=other.py diabetes-dual:u7 || rc=$?
test "$rc" -eq 64
docker run --rm -v "$PWD/tests:/app/tests:ro" diabetes-dual:u7 python -m unittest -v tests.test_public_app tests.test_scientific_app
```

The last command mounts only the UI tests and their helpers from the checkout. It exercises both apps with the image's models, code and result tables. The complete offline suite needs data and reference CSVs intentionally excluded from the image. Use Cloud Shell Web Preview on ports 8501 and 8502 to confirm the page identities and markers. When finished, stop and remove only these two test containers.

```bash
docker stop diabetes-public diabetes-scientific
docker rm diabetes-public diabetes-scientific
```

## Google Cloud Run overview

After verification and approval, publish one image and select the same immutable image digest for two separate Cloud Run services. Set `APP_ENTRYPOINT=app.py` for `diabetes-app` and `APP_ENTRYPOINT=app_scientific.py` for `diabetes-risk-prediction`. Keep Cloud Run's injected `PORT`. Confirm the intended project, region, service identities and access settings before updating either service. Check each new revision separately before directing traffic to it. Keep the previous revisions available for rollback.

The deployment allowlists include both entry points, the Python source modules, requirements, corrected exports and three scientific CSVs. They exclude training data, notebooks, tests, reports, offline references and local secrets. These filters do not remove research files from the Git repository.
