
# Household Electricity Demand Forecasting

## Project Overview

This project investigates household electricity demand forecasting using statistical models, machine learning and a pretrained time-series foundation model. The aim is to predict hourly electricity demand for the next 24 hours and compare the accuracy of 13 forecasting models.

**Student:** Jayanth Nadipireddy  
**Student ID:** 24137094  
**University:** University of Hertfordshire  
**Programme:** MSc Data Science with Advanced Research

## Project Objectives

- Perform exploratory data analysis on household electricity consumption.
- Identify trends, seasonality and stationarity in time-series data.
- Develop statistical and machine learning forecasting models.
- Evaluate a pretrained foundation model for electricity demand forecasting.
- Compare forecasting models using common evaluation metrics.
- Predict electricity demand for the next 24 hours.
- Identify the most suitable model for practical forecasting.

## Dataset

The project uses the Individual Household Electric Power Consumption dataset from the UCI Machine Learning Repository.

The dataset contains minute-level household electricity measurements from December 2006 to November 2010.

- **Target variable:** Global_active_power (kW)
- **Original frequency:** One minute
- **Resampled frequency:** One hour
- **Forecast horizon:** 24 hours
- **Testing period:** 14 days
- **Testing observations:** 336 hourly observations
- **Test start:** 12 November 2010 at 21:00
- **Test end:** 26 November 2010 at 20:00

[Dataset Source](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

[Download Dataset](https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip)


## Project Methodology

| Part | Description |
|---|---|
| Part 1 | Data preparation, EDA, seasonality and stationarity analysis |
| Part 2 | Forecasting problem definition and evaluation metrics |
| Part 3 | Benchmark forecasting models |
| Part 4 | SARIMA modelling and residual diagnostics |
| Part 5 | SARIMAX modelling with additional variables |
| Part 6 | Machine learning models and feature engineering |
| Part 7 | Chronos-Bolt foundation model |
| Part 8 | Model comparison, error analysis and future forecasting |
| Part 9 | Research questions and critical discussion |
| Part 10 | Final forecasting report |

## Forecasting Models

### Benchmark Models

- Mean Forecast
- Naive Forecast
- Daily Seasonal Naive
- Weekly Seasonal Naive
- Drift Forecast

### Statistical Models

- SARIMA
- SARIMAX Calendar
- SARIMAX Electrical
- SARIMAX Combined

### Machine Learning Models

- Random Forest
- XGBoost
- LightGBM

### Foundation Model

- Chronos-Bolt Small

## Feature Engineering

The following features were used to improve forecasting performance:

- Historical electricity demand
- Lag features
- Rolling-window statistics
- Hour of the day
- Day of the week
- Weekend indicators
- Calendar features
- Historical electrical measurements

Feature importance and feature-group ablation were used to investigate the contribution of different features.

## Evaluation Metrics

The models were evaluated using the following metrics:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **MAPE:** Mean Absolute Percentage Error
- **sMAPE:** Symmetric Mean Absolute Percentage Error
- **MASE:** Mean Absolute Scaled Error

Lower metric values indicate better forecasting performance.

## Model Performance

The following table presents the forecasting results ranked by RMSE.

| Rank | Model | MAE | RMSE | MAPE (%) | sMAPE (%) | MASE |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Chronos-Bolt | 0.4364 | 0.6455 | 54.6619 | 39.1617 | 0.6855 |
| 2 | Random Forest | 0.4811 | 0.6818 | 68.4956 | 42.4472 | 0.7557 |
| 3 | LightGBM | 0.4901 | 0.6968 | 70.6813 | 42.4706 | 0.7698 |
| 4 | SARIMAX Combined | 0.5334 | 0.7112 | 74.0160 | 50.2154 | 0.8379 |
| 5 | XGBoost | 0.4993 | 0.7148 | 72.7693 | 43.1227 | 0.7842 |
| 6 | SARIMA | 0.5297 | 0.7225 | 71.3709 | 50.6780 | 0.8320 |
| 7 | SARIMAX Electrical | 0.5589 | 0.7298 | 80.5087 | 53.0660 | 0.8779 |
| 8 | SARIMAX Calendar | 0.5572 | 0.7439 | 76.9340 | 52.3007 | 0.8753 |
| 9 | Weekly Seasonal Naive | 0.5690 | 0.8275 | 70.2277 | 46.7779 | 0.8938 |
| 10 | Mean | 0.6684 | 0.8297 | 97.9952 | 62.2449 | 1.0499 |
| 11 | Daily Seasonal Naive | 0.5765 | 0.8953 | 74.6066 | 48.7376 | 0.9055 |
| 12 | Drift | 1.1404 | 1.3463 | 216.6917 | 79.2003 | 1.7913 |
| 13 | Naive | 1.1406 | 1.3465 | 216.7438 | 79.2023 | 1.7916 |

## Key Findings

- Chronos-Bolt achieved the best overall forecasting performance with an RMSE of 0.6455 kW.
- Random Forest was the strongest conventional machine learning model.
- SARIMAX Combined was the best statistical forecasting model.
- Weekly Seasonal Naive was the strongest benchmark model.
- Chronos-Bolt reduced RMSE by approximately 22% compared with the strongest benchmark.
- Calendar features contributed to improving forecasting performance.
- Sudden increases in electricity demand remained difficult to predict.



## Technologies and Libraries

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Statsmodels
- Scikit-learn
- XGBoost
- LightGBM
- PyTorch
- Chronos Forecasting

## Installation

Install the required Python libraries using the following command:

```bash
python -m pip install notebook numpy pandas matplotlib seaborn scipy statsmodels scikit-learn joblib threadpoolctl requests xgboost lightgbm torch "chronos-forecasting>=1.5.0,<3"
```

## How to Run the Project

1. Download or clone this GitHub repository.
2. Install the required Python libraries.
3. Open Jupyter Notebook using:

```bash
jupyter notebook
```

4. Open `household_electricity_forecasting.ipynb`.
5. Restart the kernel and run all cells in order.
6. The notebook will download and prepare the dataset.
7. Run Parts 1 to 8 to generate the forecasts and evaluation results.
8. View the generated graphs and results in the `outputs` folder.

The notebook can also be executed using Google Colab.

Internet access is required to download the dataset and the pretrained Chronos-Bolt model.

SARIMA and SARIMAX models may require additional execution time. GPU access is optional for Chronos-Bolt inference.

## Reproducibility

The project uses a chronological training and testing split to preserve the time-series structure.

All forecasting models are evaluated using the same 14-day testing period and 24-hour forecasting horizon.

Historical measurements and known calendar features are used to avoid using unknown future electrical measurements during forecasting.

The notebook includes Markdown explanations, model implementation, evaluation tables and saved visualisations.

Exact library versions have not been locked, so execution time and results may vary between environments.

## Limitations

- The dataset represents electricity consumption from only one household.
- Sudden peaks in electricity demand are difficult to predict.
- SARIMA and SARIMAX use different training periods, limiting direct AIC and BIC comparisons.
- Future electrical measurements are not available at the forecast origin.
- Advanced models require additional computational resources.
- The testing period is limited to 14 days.

## Future Improvements

- Include weather and temperature information.
- Use data from multiple households.
- Evaluate the models over a longer testing period.
- Improve feature selection and hyperparameter tuning.
- Investigate additional time-series foundation models.
- Improve forecasting accuracy during peak electricity demand.
- Extend prediction interval comparisons across more models.

## Conclusion

This project compared 13 forecasting models for predicting household electricity demand over a 24-hour forecasting horizon.

Chronos-Bolt achieved the best overall forecasting accuracy, while Random Forest performed best among the conventional machine learning models. Weekly Seasonal Naive was the strongest benchmark, showing the importance of weekly electricity consumption patterns.

Although advanced models improved forecasting accuracy, sudden changes in electricity demand remained challenging.

Overall, Chronos-Bolt is recommended because of its forecasting accuracy and ability to provide prediction intervals. Random Forest is also a suitable alternative when feature interpretation is important.

## Final Report

The final report includes the methodology, forecasting results, visualisations, critical analysis, six research questions and conclusions.

[View Final Report](Household_Electricity_Forecasting_Final_Report.pdf)

## References

1. UCI Machine Learning Repository. [Individual Household Electric Power Consumption Dataset](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

2. Hyndman, R. J. and Athanasopoulos, G. (2021). [Forecasting: Principles and Practice, Third Edition](https://otexts.com/fpp3/).

3. Ansari et al. (2024). [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815).

4. Amazon Science. [Chronos Forecasting Repository](https://github.com/amazon-science/chronos-forecasting).

5. [Chronos-Bolt Small Pretrained Model](https://huggingface.co/amazon/chronos-bolt-small).

## Acknowledgements

This project was developed as part of the MSc Data Science with Advanced Research programme at the University of Hertfordshire.

The dataset was obtained from the publicly available UCI Machine Learning Repository for academic and research purposes.
