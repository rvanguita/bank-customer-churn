# Bank Customer Churn

![](assets/img/cape.webp)

## Introduction

The acquisition of new customers is always associated with a significant financial investment on the part of the company. Therefore, it is essential to avoid losing any customers and to identify the motivations behind their departure. In this project, an analysis of the data from a bank located in Europe was conducted to identify these motivations. Additionally, a machine learning classification model was used to predict which customers are most likely to leave the bank.

## Objective

The objective of this project is to analyze and develop the training of a machine learning model to identify which customers have a higher tendency to churn. A comparison was also made between different classification methods (catboost, lightgbm, and xgboost) using the following validation metrics: Accuracy, Precision, Recall, F1 Score, ROC AUC, Matthews Correlation Coefficient, Cohen Kappa, and Log Loss.


### Repository Layout

The file **__main.ipynb__** presents all the code and other analyses performed on the data. In the **__assets/img__** folder, you can find all the images used in this document. In the **__data/__** folder, you will find the CSV file with the original data. The **__scripts/evaluate.py__** script measures the models and writes **__results/metrics.json__**. The **__requirements.txt__** file is where all the libraries used in this project are listed

## [Data Set](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn)

The dataset was obtained from Kaggle, where a variety of information about it is available, including descriptions of the meaning of each column and the types of data we might encounter, such as categorical, numerical, and so on. This information can be found in the **main.ipynb** file, right at the beginning of the document. I will not include this information here in the README.md to avoid cluttering the content.

## Methodology and Results

After conducting an initial analysis to identify possible duplicate rows, incorrect variable types in the DataFrame, and missing rows, it was possible to determine the proportion of customers who chose to leave. The figure below illustrates this percentage, revealing that **20.38%** of customers opted to leave the bank, pertaining to the period during which the database was developed.

![](assets/img/1.png)

Below is another bar chart analyzing each item in relation to customers who left the bank (red) or stayed (blue). The values analyzed include: Gender, Geography, Card Type, NumOfProducts, HasCrCard, IsActiveMember, Complain, and Satisfaction Score. It is possible to observe that most of this data does not have a significant impact on the number of customers who left the service. In the case of Complaints, we have a different analysis: almost everyone who made a complaint left the bank, and only 10 of the 2,044 customers who complained (**0.5%**) remained with the institution. For the purposes of model training, this item was not used, as the goal of this work is to develop training with various classification models. On the other hand, from a business model perspective, this is quite concerning. It is highly likely that this company has a customer support team facing serious issues, and measures should be taken to avoid such situations.

![](assets/img/2.png)

This entire work uses the same color code described in the paragraph above. In the chart below, it is possible to observe six histograms of the following topics: CreditScore, Age, Balance, Estimated Salary, Points Earned, and Tenure. The only one that shows a different average value among customers who left the company is Age.

![](assets/img/3.png)

Below is a scatter plot showing the relationship between balance and age. There is a predominance of customers who left the company in the age range of 50 to 65 years, regardless of their account balance.

![](assets/img/4.png)

A boxplot was also created using the following data: CreditScore, Age, Balance, NumOfProducts, EstimatedSalary, Satisfaction Score, and Points Earned. This plot was used to identify potential outliers and assess if any of these values were more prevalent among customers who left or remained with the bank. For this project, this was an initial exploratory analysis, with no actions taken regarding the outliers found.

![](assets/img/5.png)

![](assets/img/6.png)

Before starting the tests with the three classification models, several modifications and additions were made to the data. As part of feature engineering, a new column was created with grouped age ranges as follows: '0-24' < '25-34' < '35-44' < '45-54' < '55-64' < '65+'. The reason for this was to help the models more easily identify which age groups have a higher likelihood of leaving the bank. Another column was also created to categorize each customer's balance as 'Negative' < 'Low' < 'Medium' < 'High', once again making it easier for the model to identify customers with higher or lower balance values. Both of these variables were encoded using the OrdinalEncoder, along with the card type.

By analyzing the data, a possible trend was identified between age, balance, and the likelihood of customers leaving the bank. For this reason, these two variables were passed through PolynomialFeatures, generating a second-degree polynomial and creating three new columns: Age^2, Age*Balance, and Balance^2.

Additionally, the StandardScaler was applied to the following columns: 'CreditScore', 'Balance', 'EstimatedSalary', and 'Point Earned'. Finally, the OneHotEncoder was used for the columns: 'Gender', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'Satisfaction Score', and 'Geography'.

At the end of this process, I obtained a DataFrame with the following columns: 'Age_poly', 'Balance_poly', 'Age^2_poly', 'Age Balance_poly', 'Balance^2_poly', 'CreditScore_StandardScaler', 'Balance_StandardScaler', 'EstimatedSalary_StandardScaler', 'Point Earned_StandardScaler', 'Card_Type_OrdinalEncoder', 'BalanceCategory_Encoded', 'AgeGroup_Encoded', 'Gender_Male','NumOfProducts_2', 'NumOfProducts_3', 'NumOfProducts_4', 'HasCrCard_1', 'IsActiveMember_1', 'Satisfaction Score_2', 'Satisfaction Score_3', 'Satisfaction Score_4', 'Satisfaction Score_5', 'Geography_Germany', 'Geography_Spain'.

With the definition of the columns to be used and the proper data preprocessing, it became feasible to analyze the correlation among the dataset variables. The figure below illustrates this correlation, implemented using the Pearson correlation coefficient, and visualized through a heatmap. When examining the row corresponding to the target variable Exited, it is noticeable that some variables exhibit a positive correlation (such as Age^2) while others show a negative correlation, such as AgeGroup_Encoded. These variables demonstrate potential relevance in identifying patterns associated with customer churn, indicating that they may have a significant impact on the performance of machine learning models for churn prediction.

![](assets/img/11.png)

With the data prepared, the classification models CatBoost, LightGBM, and XGBoost were compared, each with hyperparameters tuned by an Optuna search. The 10,000 rows were split with `train_test_split` into 8,000 for training and 2,000 for testing. The models were compared by 5-fold cross-validation with `StratifiedKFold` on the training rows only, and the encoders and scalers were refitted inside each fold. The table shows the mean ± standard deviation of the five folds. F1 is a macro average: both classes weigh the same, so the minority churn class counts as much as the majority.

| Model | ROC AUC | Log Loss | Accuracy | F1 (macro) | Matthews Corrcoef |
|:--|:-:|:-:|:-:|:-:|:-:|
| CatBoost | 0.8685 ± 0.0159 | 0.3333 ± 0.0163 | 0.8640 ± 0.0062 | 0.7574 ± 0.0120 | 0.5385 ± 0.0230 |
| XGBoost | 0.8647 ± 0.0159 | 0.3382 ± 0.0164 | 0.8632 ± 0.0077 | 0.7589 ± 0.0144 | 0.5381 ± 0.0278 |
| LightGBM | 0.8528 ± 0.0167 | 0.3927 ± 0.0189 | 0.8289 ± 0.0082 | 0.7524 ± 0.0133 | 0.5080 ± 0.0274 |

CatBoost was selected because it has the highest mean cross-validation ROC AUC. It is a narrow choice: CatBoost was ahead of XGBoost in all five folds, but the average advantage (0.8685 against 0.8647) is smaller than the variation from one fold to another (about 0.016). The test rows played no part in it.

Each model was then trained on the 8,000 training rows and measured once on the 2,000 test rows:

| Model | ROC AUC | Log Loss | Accuracy | F1 (macro) | Matthews Corrcoef |
|:--|:-:|:-:|:-:|:-:|:-:|
| CatBoost | 0.8746 | 0.3202 | 0.8705 | 0.7636 | 0.5464 |
| XGBoost | 0.8741 | 0.3219 | 0.8680 | 0.7628 | 0.5406 |
| LightGBM | 0.8606 | 0.3826 | 0.8390 | 0.7619 | 0.5282 |

Accuracy says little here, because about 80% of the customers stay: predicting that nobody leaves would already be right for 80.35% of the test rows. What matters is what happens to the 393 test customers who left, with the default decision threshold of 0.5:

| Model | Churners found | False alarms | Recall (churned) | Precision (churned) |
|:--|:-:|:-:|:-:|:-:|
| CatBoost | 198 of 393 | 64 | 0.5038 | 0.7557 |
| XGBoost | 202 of 393 | 73 | 0.5140 | 0.7345 |
| LightGBM | 270 of 393 | 199 | 0.6870 | 0.5757 |

CatBoost finds about half of the customers who left, and about three out of four of its alerts are correct. LightGBM, trained with balanced class weights, finds more of them at the cost of three times as many false alarms.

Fitting and predicting have different costs. These are median times for the whole pipeline, data preparation included, with 4 threads (7 fits and 31 predictions per model):

| Model | Fit, 8,000 rows | Predict, 2,000 rows |
|:--|:-:|:-:|
| CatBoost | 2.84 s | 30 ms |
| XGBoost | 0.42 s | 27 ms |
| LightGBM | 1.89 s | 140 ms |

CatBoost takes longer to train than XGBoost, but the two take about the same time to predict, so speed was not a reason to prefer XGBoost.

Two notes on these numbers:

- **They replace earlier ones.** A previous version of this README reported the selected model on the same rows it had been trained on, which inflated the results. Its cross-validation table also came from the last of the five folds only. All the numbers in this section were measured again.
- **They may still be slightly optimistic.** The hyperparameters came from an earlier search that used all 10,000 rows, test rows included.

To reproduce them, run `python scripts/evaluate.py`. It writes every metric, fold, and time to [`results/metrics.json`](results/metrics.json), along with the library versions used.

The confusion matrix and the ROC curve below show CatBoost on the test rows. It classified 1,543 of the 1,607 customers who stayed correctly and missed 195 of the 393 who left.

![](assets/img/7.png)


![](assets/img/8.png)



To interpret the model, the SHAP (SHapley Additive exPlanations) library was used to identify the variables with the greatest impact on the CatBoost predictions for the test rows. The values are in log-odds: positive values push the prediction towards churn.

Having exactly two products (`NumOfProducts_2`) has the largest average impact and lowers the predicted risk. Being an active member comes next and also lowers it. Age follows, through `Age_poly` and `Age^2_poly`: older customers generally get a higher predicted risk, in line with the exploratory analysis. Having three products affects few customers, but it produces some of the strongest pushes towards churn. These values describe how the model uses the variables, not what causes a customer to leave.

![](assets/img/9.png)


![](assets/img/10.png)

## Conclusion

This study aimed to analyze the dataset of a European banking institution with the purpose of training a machine learning model capable of predicting which customers are likely to leave the company (churn) and identifying the possible factors that contribute to this decision.

Early in the project, a critical issue was identified: almost all customers who had submitted complaints ended up terminating their relationship with the bank. From an analytical standpoint, this variable introduced a significant bias, disproportionately simplifying the identification of customers prone to churn. For this reason, this column was excluded from the analysis. Furthermore, it is recommended that the institution conduct a deeper investigation within the departments responsible for customer service and issue resolution to better understand the underlying causes of these complaints.

After data preprocessing, CatBoost, XGBoost, and LightGBM were compared by cross-validation on the training rows, and each one was then measured on 2,000 customers it had not seen. CatBoost was selected, by a narrow margin over XGBoost. On those customers it reaches a ROC AUC of 0.8746 and finds about half of the ones who left, with about three out of four alerts correct. The exceptionally high metrics of an earlier version came from measuring the model on its own training rows, so they were not evidence of a bias in the dataset.

At the end of the project, interpretability techniques also made it possible to identify the variables with the greatest impact on customer classification: having exactly two products, being an active member, and age.
