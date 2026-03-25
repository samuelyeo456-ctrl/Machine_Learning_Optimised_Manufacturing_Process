# Machine_Learning_Optimised_Manufacturing_Process
This is a ML classification project for injection molding quality using SVM, Random Forest, and Decision Trees. Optimized via SMOTE and RFE.

Project Objectives
- Classification: Define and implement machine learning models to categorize manufacturing states into three conditions: Normal1 (benchmark), Condition1, and Condition4 (deviations).
- Validation: Apply 4-fold cross-validation to ensure model generalizability across a dataset of 116 records.
- Optimization: Use SMOTE (Synthetic Minority Over-sampling Technique) to balance class distribution and improve minority class prediction.
- Feature Engineering: Utilize Recursive Feature Elimination (RFE) to identify the most critical technical parameters.

Technical Stack
Language: Python
Algorithms:
- Decision Tree: Interpretable model optimized with pre-pruning.
- Support Vector Machine (SVM): High-dimensional classifier testing Linear, Polynomial, and RBF kernels.
- Random Forest: Ensemble learning method leveraging bagging for high robustness.
- Libraries: SMOTE (imbalanced-learn), Scikit-learn (GridSearch, RandomSearch, RFE).

Methodology & Process
- Data Preprocessing: Handled null values and outliers from 12 initial parameters, including Cylinder Heating Zones and Injection Pressure.
- Balancing: Applied SMOTE to the training data to increase "Condition1" representation, boosting its accuracy by 12% in the Decision Tree model.
- Tuning: Conducted Grid Search and Random Search to find optimal hyperparameters (e.g., criterion, max depth, C, gamma).
- Feature Selection: Employed RFE to reduce computational load and simplify the model while maintaining or improving accuracy.
