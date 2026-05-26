# Energy Consumption Prediction — Seattle Buildings

Predicting energy consumption of non-residential buildings, with a REST API designed for citizens.

## Context

The City of Seattle wants to anticipate the energy needs of its non-residential buildings without costly on-site surveys.  
This project delivers a Machine Learning model trained on 2016 energy benchmarking data, exposed through a public-facing REST API.

## Dataset

Public dataset — Seattle Building Energy Benchmarking 2016  
[Download dataset](https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/Data_Scientist_P4/2016_Building_Energy_Benchmarking.csv)

3,376 buildings · 46 features · target: energy consumption (kBtu)

## Part 1 — Modelling

* Exploratory data analysis and cleaning (3,376 → 1,494 rows after outlier treatment)
* Benchmark of 4 supervised models
* Hyperparameter tuning via GridSearchCV (216 combinations, 5 folds)
* Model selection based on R² score

### Benchmark Results

| Model                | R² (cross-val) | Notes                       |
| -------------------- | -------------- | --------------------------- |
| **CatBoost (tuned)** | **0.792**      | Selected model              |
| Random Forest        | 0.650          | Close but lower performance |
| Linear Regression    | 0.589          | Stable but higher errors    |
| XGBoost              | 0.528          | Strong overfitting          |

### Best Hyperparameters (CatBoost)

``` text
depth=4, learning_rate=0.02, l2_leaf_reg=1,
random_strength=3, bagging_temperature=0, rsm=0.85
```

### Top Features

| Feature                             | Importance |
| ----------------------------------- | ---------- |
| PropertyGFATotal (total floor area) | 0.76       |
| NumberofBuildings                   | 0.09       |
| TypeGroup (building use)            | 0.09       |

## Part 2 — API Deployment

The API targets **citizens** — inputs were intentionally limited to information they can easily provide (floor area, number of floors, location…), without complex technical data.

The model was retrained on 8 citizen-friendly features, achieving a R² of 0.775 — an acceptable trade-off between performance and usability.

### API Input Features

| Feature           | Type   | Description              |
| ----------------- | ------ | ------------------------ |
| PropertyGFATotal  | float  | Total floor area (sqft)  |
| NumberofBuildings | int    | Number of buildings      |
| NumberofFloors    | int    | Number of floors         |
| nb_sources        | int    | Number of energy sources |
| building_age      | int    | Building age (years)     |
| Longitude         | float  | Longitude                |
| Latitude          | float  | Latitude                 |
| TypeGroup         | string | Primary building use     |

### Deployment Stack

* Model packaged with **BentoML**
* Exposed as a **REST API**
* Deployable on **AWS App Runner**

## Tech Stack

| Component  | Technology                      |
| ---------- | ------------------------------- |
| Modelling  | Scikit-learn, CatBoost, XGBoost |
| Packaging  | BentoML                         |
| Deployment | AWS App Runner                  |
| Language   | Python 3.11                     |

## Project Structure

``` text
ml-prediction-energie/
├── notebook.ipynb      # Exploratory analysis & benchmark
├── service.py          # BentoML service
├── validation.py       # Model validation
├── bentofile.yaml      # BentoML configuration
└── README.md
```

## Note

Running the full pipeline requires training the model first (see `notebook.ipynb`) and building the BentoML image before serving the API.
