"""1. Setup

## 1. Setup
Import the libraries and set the data paths (override with RAW_PATH / CLEAN_PATH).

Run through src/run_pipeline.py: all steps share one namespace, like notebook cells.
"""
import os, re, time, warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              RandomForestRegressor, GradientBoostingRegressor)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
                             r2_score, mean_absolute_error)

RAW   = os.environ.get("RAW_PATH", "data/raw/films_raw.csv")          # scraped data
CLEAN = os.environ.get("CLEAN_PATH", "data/processed/films_clean.csv")  # cleaned data
print("Libraries loaded")
