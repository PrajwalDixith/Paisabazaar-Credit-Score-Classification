**Business Context & Objective**

Paisabazaar is a leading financial services platform that assists customers in discovering, comparing, and applying for banking and credit products such as loans and credit cards. A critical pillar of financial underwriting and risk management is accurately assessing the creditworthiness of an individual. A customer’s credit score serves as a primary indicator of their likelihood to repay borrowed funds on time. The objective of this project—titled Paisabazaar Credit Score Classification—is to analyze customer financial profiles and build robust, deployment-ready Machine Learning models capable of accurately classifying individuals into credit score categories. Doing so enables Paisabazaar to streamline loan approvals, minimize default risks, and deliver personalized financial product recommendations.

**Data Understanding & Preparation**

The project begins with a comprehensive exploration of the customer dataset to examine its structure, variable types, statistical distributions, duplicate entries, and missing values. In accordance with production-grade coding standards, data cleaning and wrangling steps are implemented systematically with exception handling and clear documentation. Anomalies, inconsistent entries, and missing values are treated using appropriate imputation techniques, while extreme outliers are handled to prevent skewing model performance.

**Exploratory Data Analysis (UBM Approach)**

To extract meaningful business insights, Exploratory Data Analysis (EDA) is conducted using the structured UBM (Univariate, Bivariate, and Multivariate) rule, generating at least 15 logical visualizations. Key financial drivers—such as annual income, monthly in-hand salary, credit card usage, outstanding debt, payment behavior, and credit history age—are examined individually and in relation to the target credit score. Each chart is paired with three core business evaluations: the rationale behind selecting the chart, the key insights uncovered, and whether those insights drive positive business growth or highlight potential risk factors. Additionally, three statistical hypothesis tests are formulated and executed to validate critical assumptions observed during EDA.

**Feature Engineering & Preprocessing**

Before modeling, categorical features are transformed into numerical formats using appropriate encoding techniques. Feature manipulation and selection are performed to minimize multicollinearity and retain only the most predictive variables. Where necessary, numerical features are transformed and scaled, and class imbalance in the target variable is addressed so that the models do not become biased toward majority credit score classes. The dataset is then split into training and testing sets using an appropriate ratio to ensure unbiased evaluation.

**Machine Learning Modeling & Evaluation**

Multiple classification algorithms are trained, evaluated, and compared using performance metrics aligned with business impact—prioritizing metrics such as Accuracy, Precision, Recall, and F1-Score to balance approving creditworthy customers while minimizing high-risk loan defaults. Cross-validation and hyperparameter tuning techniques are applied to each model to optimize performance and verify measurable improvements over baseline scores. Finally, feature importance and model explainability techniques are used to interpret the key drivers behind the final model’s predictions.

**Conclusion & Deployment Readiness**

The best-performing model is saved as a serialized file (Pickle/Joblib) and tested on unseen data as a sanity check. Ultimately, this end-to-end, error-free pipeline provides Paisabazaar with a reliable, data-driven decision-support system that enhances risk management, improves customer experience, and supports sustainable business growth.
