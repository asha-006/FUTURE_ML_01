# Sales and Demand Forecasting Using Machine Learning

## Project Overview
This project develops a Machine Learning system to forecast future sales using historical sales data. It helps businesses understand demand patterns and make better inventory and sales planning decisions.

## Objectives
- Analyze historical sales data.
- Identify sales trends and patterns.
- Build a Machine Learning forecasting model.
- Predict future sales for different stores and items.
- Generate business insights and visual reports.

## Dataset
**Dataset:** Store Item Demand Forecasting Challenge  
**Source:** [Kaggle Dataset](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)

The dataset contains historical daily sales records for 10 stores and 50 items.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Joblib
- streamlit

## Methodology
1. Data loading and preprocessing.
2. Exploratory Data Analysis.
3. Missing value and duplicate checks.
4. Date-based feature engineering.
5. Lag and rolling average feature creation.
6. Time-based training and validation split.
7. Random Forest model training and optimization.
8. Recursive time-series forecasting.
9. Model evaluation and error analysis.
10. Business insights and report generation.

## Model Performance

Final Recursive Validation Results:

| Metric | Value |
|---|---:|
| MAE | 6.6174 |
| RMSE | 8.7167 |
| WAPE | 12.1128% |

## Forecast Results
- Forecast period: January 1, 2018 – March 31, 2018.
- Total predictions: 45,000.
- Stores covered: 10.
- Items covered: 50.

## Business Insights
- Store 2 has the highest forecasted sales.
- Store 7 has the lowest forecasted sales.
- Item 28 has the highest forecasted demand.
- Item 5 has the lowest forecasted demand.
- March 2018 has the highest forecasted monthly sales.

## Project Outputs
- `sales_forecast_submission.csv` – Final sales predictions.
- `outputs/visualizations/` – Forecast charts.
- `outputs/reports/` – Business and model evaluation reports.
- `Sales_Forecasting.ipynb` – Complete project notebook.
- `requirements.txt` – Required Python libraries.

## How to Run the Project

1. Clone the repository:

   ```bash
   git clone https://github.com/asha-006/FUTURE_ML_01.git
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place the downloaded dataset files in the `data/` folder.

4. Open `Sales_Forecasting.ipynb` using Jupyter Notebook.

5. Run all notebook cells.

## Conclusion
This project demonstrates how Machine Learning and time-series forecasting can help businesses predict future demand, improve inventory management, identify sales trends, and make data-driven decisions.

---

**Internship:** Future Interns – Machine Learning Internship  
**Task:** FUTURE_ML_01 – Sales and Demand Forecasting  
**GitHub:** https://github.com/asha-006/FUTURE_ML_01
