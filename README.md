# cs439-wildfire-project
# Predicting Wildfire Burn Area and Socio-Economic Risk Exposure
**CS 439: Intro to Data Science — Final Project**

## Team Members
* Shreyas Rajashekhara
* Anish Jha

## Project Overview
This project uses supervised machine learning regression to predict wildfire burn area and assess local socio-economic risk exposure. We integrate three distinct datasets:
1. **Kaggle US Wildfire Data:** Spatial coordinates, dates, ignition causes, vegetation types, and 7-, 15-, and 30-day pre-discovery weather windows.
2. **US Drought Monitor:** Weekly state-level drought severity scores.
3. **US Census Bureau WUI:** Housing density and county-level population statistics.

## Repository Structure
- `data/` — Contains raw and processed datasets.
- `notebooks/` — Jupyter notebooks used for Exploratory Data Analysis (EDA) and early prototyping.
- `src/` — Modular Python scripts for data cleaning, feature engineering, modeling, and evaluation.
- `results/` — Saved figures, metrics tables, and model evaluation outputs.

## How to Run the Code
1. Install required dependencies:
   ```bash
   pip install -r requirements.txt
