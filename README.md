# Fraud Detection Analysis

## Project Overview
This project implements a machine learning solution to detect fraudulent credit card transactions using the Credit Card 2023 dataset. The analysis employs a **Random Forest Classifier** to build a predictive model that can identify fraudulent transactions with high accuracy and reliability.

## Dataset
- **Source**: Credit Card 2023 Dataset
- **Features**: 28 numerical features (V1-V28) plus Amount and Time
- **Target Variable**: Class (0 = Legitimate, 1 = Fraudulent)
- **Preprocessing**: The dataset undergoes standardization and outlier detection to ensure data quality

## Project Workflow

### 1. **Data Loading & Exploration**
   - Load credit card transaction data using pandas
   - Display basic dataset information and statistics
   - Check for missing values and duplicates
   - Analyze the distribution of fraudulent vs. legitimate transactions

### 2. **Data Preprocessing**
   - **Outlier Detection**: Identify outliers using Z-score method (threshold: |z| > 3)
   - **Feature Analysis**: Check normal distribution fit for all numerical features
   - **Correlation Analysis**: Generate correlation matrix heatmap to identify feature relationships
   - **Standardization**: Normalize the Amount variable using StandardScaler

### 3. **Data Splitting**
   - Split data into 80% training and 20% test sets
   - Maintain class distribution using stratified sampling
   - Verify balanced class ratios across train and test sets

### 4. **Model Development**
   - **Algorithm**: Random Forest Classifier
   - **Hyperparameters**:
     - n_estimators: 300
     - max_depth: 10
     - min_samples_split: 5
     - random_state: 42
   - **Validation**: 5-fold cross-validation using F1-score

### 5. **Model Evaluation**
   - Classification Report (Precision, Recall, F1-Score)
   - Confusion Matrix visualization
   - ROC Curve and AUC Score
   - Feature Importance analysis

## Results
The trained Random Forest model provides:
- **Classification Metrics**: Comprehensive precision, recall, and F1-scores
- **ROC AUC Score**: High discriminative ability between fraudulent and legitimate transactions
- **Feature Importance**: Ranking of most influential features for fraud detection
- **Confusion Matrix**: Visual representation of true positives, false positives, true negatives, and false negatives

## Key Visualizations
1. **Normal Distribution Fits**: Distribution analysis for each feature
2. **Correlation Matrix Heatmap**: Feature relationship analysis
3. **Confusion Matrix**: Model prediction accuracy visualization
4. **Feature Importance Bar Plot**: Top contributing features
5. **ROC Curve**: Model performance across different thresholds

## Dependencies
```
pandas
numpy
seaborn
matplotlib
scipy
scikit-learn
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. Ensure the credit card dataset is placed at: `C:\Users\Dell\Downloads\creditcard_2023.csv\creditcard_2023.csv`
2. Open the Jupyter notebook: `Fraud Detection Analysis.ipynb`
3. Run all cells sequentially to:
   - Load and explore the data
   - Perform data preprocessing and analysis
   - Train the Random Forest model
   - Evaluate model performance
   - Visualize results

## File Structure
```
fraud-detection-analysis/
├── Fraud Detection Analysis.ipynb   # Main analysis notebook
├── README.md                         # Project documentation
└── requirements.txt                  # Python dependencies
```

## Model Performance Highlights
- **Cross-validation F1-Score**: Robust performance estimation across 5 folds
- **Test Set Evaluation**: Classification metrics and ROC-AUC for generalization assessment
- **Feature Importance**: Identification of key fraud indicators

## Future Improvements
- Hyperparameter tuning using GridSearchCV for optimal model configuration
- Implementation of additional algorithms (XGBoost, Gradient Boosting)
- Handling class imbalance with techniques like SMOTE
- Feature engineering to create new predictive variables
- Model deployment for real-time fraud detection

## Author
Adam Abdelbaqi

## License
MIT License

## Acknowledgments
- Dataset: Credit Card 2023 Dataset
- Libraries: scikit-learn, pandas, matplotlib, seaborn
