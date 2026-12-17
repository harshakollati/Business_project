# AI for Real-Time Anomaly Detection in Industrial IoT Systems

## Project Overview

This project involves anomaly detection in industrial Internet of Things (IIoT) systems through implementation of machine learning. It involves detection of unique behaviour in industrial sensors that can be caused by malfunction or abnormal operation.

For the purpose of this project, the Skoltech Anomaly Benchmark (SKAB) dataset is implemented together with the Isolation Forest model.

## Objectives

To analyse industrial sensor readings and detect abnormality in them.

Performing of data preprocessing and feature engineering.

Implementation and assessing of models of anomaly detection.

Comparison of machine learning with statistical and naive methods.

Implementation of a Streamlit app for anomaly detection.


## Dataset

The project uses the **Skoltech Anomaly Benchmark (SKAB)** dataset, containing industrial sensor measurements and labelled anomalous observations.

Dataset source: https://github.com/waico/SKAB/tree/master/data

## Methodology

Loading and exploratory data analysis.

Data cleaning and preprocessing.

Feature engineering which involves sensor differences and rolling metrics.

Experiment driven training, validation and testing.

Implementation of Naive Baseline, Median Absolute Deviation (MAD) and Isolation Forest models.

Tuning of hyperparameters using validation dataset and setting thresholds.

Evaluation using independent test dataset.

Implementation of a streamlit app.

## Model Evaluation

The final tuned Isolation Forest model achieved the following test results:

| Metric | Result |
| Accuracy | 36.60% |
| Precision | 35.09% |
| Recall | 95.86% |
| F1-score | 51.37% |
| ROC-AUC | 49.56% |

The model achieved high anomaly recall but also produced a high false alarm rate. Further improvements are required before practical industrial deployment.

## Project Structure

Business_project/
│
├── Business_project.ipynb
├── requirements.txt
├── industrial_anomaly_model.pkl
├── industrial_anomaly_detection.py
├── Project_Visualizations.docx
├── README.md
└── .gitignore


## Installation and Execution
### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Business_project
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

```bash
streamlit run industrial_anomaly_detection.py
```

### 4. Upload an industrial sensor CSV file

Upload an individual SKAB experiment CSV file through the application to generate anomaly predictions and visualisations.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Jupyter Notebook
- Joblib

## Limitations

- The application relies on uploading CSV files instead of receiving a live industrial sensor feed.
- The algorithm has a high number of false alarms.
- The testing ROC-AUC for this algorithm suggests its inability to differentiate between normal and anomalous records using scoring.
- Additional testing should be done before the implementation of the algorithm in industry.

## Future Improvements

- Decrease the number of false alarms.
- Experiment with other methods of anomaly detection.
- Optimize feature engineering and thresholds.
- Get live sensor data streams.
- Test the algorithm on more industrial datasets.



**Project:** AI for Real Time Anomaly Detection in Industrial IoT Systems
