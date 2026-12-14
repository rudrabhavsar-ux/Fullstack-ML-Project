# End to End ML Project: Student Math Score Predictor

An end-to-end machine learning project that predicts a student's **math score** from demographic details and their reading and writing scores. It covers the full lifecycle: EDA, model training, a modular training pipeline, a Flask web app, Docker packaging and deployment on AWS EC2.

## Features

- Modular training pipeline: data ingestion, transformation and model training
- Compares 8 regression models with `GridSearchCV` and saves the best one by test R²
- Preprocessing (imputation, one-hot encoding, scaling) saved as a reusable artifact
- Flask web app with a landing page and a prediction form
- Custom logging and exception handling
- Dockerized and served with Gunicorn

## Dataset

1,000 student records with 8 columns.

| Column | Type | Values |
|---|---|---|
| `gender` | categorical | female, male |
| `race_ethnicity` | categorical | group A to group E |
| `parental_level_of_education` | categorical | some high school, high school, some college, associate's degree, bachelor's degree, master's degree |
| `lunch` | categorical | standard, free/reduced |
| `test_preparation_course` | categorical | none, completed |
| `reading_score` | numeric | 17 to 100 |
| `writing_score` | numeric | 10 to 100 |
| `math_score` | numeric (**target**) | 0 to 100 |

The source file is `notebook/data/stud.csv`.

## Tech stack

Python 3.13, Flask, Gunicorn, pandas, NumPy, SciPy, scikit-learn, dill. Training and experimentation also use XGBoost, CatBoost, Matplotlib, Seaborn and MLflow (see `requirements-dev.txt`). Docker and AWS EC2 handle deployment.

## How it works

```
stud.csv
   │
   ▼
Data Ingestion ──► Artifacts/raw.csv, train.csv, test.csv   (80/20 split)
   │
   ▼
Data Transformation ──► Artifacts/preprocessor.pkl
   │   numeric:     median imputer → StandardScaler
   │   categorical: most-frequent imputer → OneHotEncoder → StandardScaler
   ▼
Model Trainer ──► Artifacts/model.pkl
       Linear Regression, Decision Tree, KNN, Random Forest,
       XGBoost, Gradient Boosting, AdaBoost, CatBoost
       (GridSearchCV, cv=3, best model by test R²)
```

At prediction time, `PredictPipeline` loads `preprocessor.pkl` and `model.pkl`, transforms the form input and returns the predicted math score.

The training pipeline raises an error if the best model's test R² is below 0.6. In the notebook experiments, Linear Regression reached a test R² of about 0.88, and it is the model currently saved in `Artifacts/model.pkl`.

## Project structure

```
.
├── Artifacts/                  # Generated data splits, preprocessor and trained model
├── notebook/
│   └── data/stud.csv           # Raw dataset
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   ├── training_pipeline.py
│   │   └── prediction_pipeline.py
│   ├── exception.py            # Custom exception with file and line details
│   ├── logger.py               # Timestamped log files
│   └── utils.py                # save_object, load_object, evaluate_model
├── static/css/style.css
├── templates/                  # base.html, index.html, home.html
├── application.py              # Flask app entry point
├── Dockerfile
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Training and notebook dependencies
└── setup.py
```

## Getting started

### 1. Clone and set up the environment

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes the training libraries and installs the project as a package (`-e .`). If you only want to run the app, `pip install -r requirements.txt` is enough.

### 2. Train the model (optional)

The repository already includes trained artifacts. To retrain, run this from the project root:

```bash
python -m src.pipeline.training_pipeline
```

This regenerates everything in `Artifacts/` and prints the final R² score. Hyperparameter search over 8 models can take a few minutes.

### 3. Run the app

```bash
python application.py
```

Open `http://127.0.0.1:5000`. Or run it with Gunicorn:

```bash
gunicorn --bind 0.0.0.0:5000 application:application
```

## Usage

| Route | Method | Description |
|---|---|---|
| `/` | GET | Landing page |
| `/prediction` | GET | Prediction form |
| `/prediction` | POST | Returns the predicted math score |

Fill in gender, ethnicity group, parental education, lunch type, test preparation status, and the reading and writing scores to get a predicted math score.

## Docker

Build and run locally:

```bash
docker build -t ml-model .
docker run -d -p 5000:5000 ml-model
```

Then open `http://localhost:5000`. Don't open `http://0.0.0.0:5000`. Browsers can't connect to that address.

Build for a Linux server from a Windows or ARM machine:

```bash
docker build --platform linux/amd64 -t <dockerhub-username>/ml-model:latest .
docker push <dockerhub-username>/ml-model:latest
```

## Deploying on AWS EC2

1. **Launch an instance** (Amazon Linux 2023, `t3.micro`). In the security group, allow **SSH (22)** and **HTTP (80)**.
2. **Connect** with SSH or EC2 Instance Connect, then install Docker:
   ```bash
   sudo dnf update -y
   sudo dnf install -y docker
   sudo systemctl enable --now docker
   ```
3. **Pull and run the image**, mapping port 80 to the container's port 5000:
   ```bash
   sudo docker pull <dockerhub-username>/ml-model:latest
   sudo docker run -d --name ml-model --restart unless-stopped -p 80:5000 <dockerhub-username>/ml-model:latest
   ```
4. **Open** `http://<EC2-PUBLIC-IP>`. Use `http`, not `https`.

> **Cost tip:** terminate the instance when you're finished, and check for leftover volumes and Elastic IPs, so it doesn't keep using credits.

## Notes

- Logs are written to `logs/` with a timestamped filename on each run.
- `Artifacts/` must be present for the app to start. `PredictPipeline` loads `model.pkl` and `preprocessor.pkl` from it.
- Predictions are only as good as the dataset, which is small (1,000 rows). Treat the output as an estimate.

## Author

**Rudra Bhavsar**
