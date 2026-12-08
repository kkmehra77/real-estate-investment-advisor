# Real Estate Investment Advisor: Predicting Property Profitability & Future Value

A machine learning app that tells an investor (1) whether a property is a
"Good Investment" and (2) its estimated price after 5 years.

**Live App:** [paste Streamlit link here]

## Tech Stack
Python, Pandas, Scikit-learn, XGBoost, Streamlit, MLflow, Matplotlib, Seaborn

## Methodology
1. **Preprocessing:** removed duplicates, filled missing values (median for numbers,
   mode for text), created Price_per_SqFt, Age_of_Property, Amenity_Count.
2. **Targets:**
   - Good_Investment = 1 if at least 2 of 3 conditions hold: price per sqft <= city
     median, BHK >= 3, property age <= median age.
   - Future_Price_5Y = Current Price x (1 + growth rate)^5, where the growth rate
     varies by city, BHK, amenities and age (assumption-based, range 3%-15%).
3. **EDA:** 20 questions on price, size, location, correlations, amenities (charts in outputs/eda).
4. **Modeling:** 5 classifiers and 5 regressors, 80/20 train-test split,
   scaling + one-hot encoding inside a scikit-learn Pipeline.
5. **Leakage control:** Price_per_SqFt removed from classification features
   (label is built from it); growth rate column removed from all models.
6. **MLflow:** parameters, metrics, confusion matrices and models logged;
   best models registered (RealEstate_Classifier, RealEstate_Regressor).
7. **Streamlit app:** prediction form, property search filters, market insights, model info.

## Results
**Classification** (best model: [name])
| Metric | Value |
|---|---|
| Accuracy | [ ] |
| Precision | [ ] |
| Recall | [ ] |
| F1 | [ ] |
| ROC AUC | [ ] |

**Regression** (best model: [name])
| Metric | Value |
|---|---|
| RMSE | [ ] |
| MAE | [ ] |
| R2 | [ ] |

## Key Findings (from EDA)
- [Q7: most/least expensive city and average price]
- [Q4: relationship between size and price]
- [Q12/Q13: effect of schools/hospitals on price per sqft]
- [Q18/Q19: effect of parking and amenities]
- [Q20: effect of public transport]

## Limitations
- The Good_Investment label is rule-based, so classification accuracy is very high.
- The 5-year growth rate is an assumption, not real market data.
- Models were trained on a 50,000-row sample of the dataset.

## Use Cases
- Investors assessing long-term returns
- Buyers looking for high-return properties
- Real estate platforms automating listing analysis
- Building customer trust with data-backed predictions

## How to Run
pip install -r requirements.txt
python -m streamlit run src/app.py