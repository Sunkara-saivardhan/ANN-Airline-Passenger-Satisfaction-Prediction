# ANN Airline Passenger Satisfaction Prediction

A TensorFlow/Keras notebook for predicting airline passenger satisfaction from structured survey data.

## Problem

Classify passengers as satisfied or neutral/dissatisfied using travel details, delays, and service ratings.

## Tech stack

Python, Jupyter, TensorFlow, Keras, scikit-learn, pandas, NumPy

## Features

Prepare numerical and categorical fields and train a neural network for binary classification.

## Approach

The notebook combines median imputation and scaling for numerical features with imputation and one-hot encoding for categorical features. Use the notebook to inspect the model and evaluation workflow.

## Run locally

Clone the repository and create a virtual environment.

```bash
git clone https://github.com/Sunkara-saivardhan/ANN-Airline-Passenger-Satisfaction-Prediction.git
cd ANN-Airline-Passenger-Satisfaction-Prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab tensorflow keras scikit-learn pandas numpy
python -m jupyterlab
```

Open `ANN_with_classfication.ipynb`. Supply `airline_passenger_satisfaction.csv` separately. The first data-loading cell uses `/content/airline_passenger_satisfaction.csv` for Colab. If running locally, select the CSV path in your working copy before running the cells in order.

## Project structure

`ANN_with_classfication.ipynb` contains preprocessing, training, and evaluation. The dataset is supplied separately.

## Screenshot

<!-- Add a screenshot in docs/ or assets/ and link it here. -->

_Training or validation curves to be added._
