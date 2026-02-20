import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def clean_currency(x):
    if isinstance(x, str):
        x = x.replace('₹', '').replace(',', '').strip()
        if x == '': return np.nan
        return float(x)
    return x

def clean_percentage(x):
    if isinstance(x, str):
        return float(x.replace('%', ''))
    return x

def clean_number_str(x):
    if isinstance(x, str):
        return float(x.replace(',', ''))
    return x

def main():
    print("Loading data...")
    try:
        df = pd.read_csv('e:/personal project/amazon eda/amazon.csv/amazon.csv')
    except FileNotFoundError:
        # Fallback for testing environment if path matches standard structure
        df = pd.read_csv('amazon.csv/amazon.csv')

    print(f"Initial shape: {df.shape}")

    # Data Cleaning
    print("Cleaning data...")
    df['discounted_price'] = df['discounted_price'].apply(clean_currency)
    df['actual_price'] = df['actual_price'].apply(clean_currency)
    df['discount_percentage'] = df['discount_percentage'].apply(clean_percentage)
    df['rating_count'] = df['rating_count'].apply(clean_number_str)
    
    # Handle Rating
    # Some ratings might have weird chars, coercion handles it
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    
    # Drop NaNs
    df.dropna(subset=['rating', 'rating_count', 'discounted_price', 'actual_price'], inplace=True)
    
    print(f"Shape after cleaning: {df.shape}")

    # Feature Engineering
    # Encode Category (Taking main category)
    df['main_category'] = df['category'].astype(str).str.split('|').str[0]
    le = LabelEncoder()
    df['category_encoded'] = le.fit_transform(df['main_category'])

    # Features and Target for Regression
    X = df[['discounted_price', 'actual_price', 'discount_percentage', 'rating_count', 'category_encoded']]
    y_reg = df['rating']

    # 1. Linear Regression
    print("\n--- Linear Regression ---")
    X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    # 2. Logistic Regression
    print("\n--- Logistic Regression ---")
    # Binary Target: Rating >= 4.0 is 'Good' (1), else 'Average/Bad' (0)
    df['rating_class'] = (df['rating'] >= 4.0).astype(int)
    y_clf = df['rating_class']
    
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_clf, test_size=0.2, random_state=42)
    
    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train_c, y_train_c)
    y_pred_c = log_reg.predict(X_test_c)
    
    acc = accuracy_score(y_test_c, y_pred_c)
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test_c, y_pred_c))

if __name__ == "__main__":
    main()
