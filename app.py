import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(page_title="Sales Prediction App", layout="wide", initial_sidebar_state="expanded")

# Custom CSS
st.markdown("""
    <style>
    .main-header {font-size: 2.5rem; font-weight: bold; color: #1f77b4; text-align: center; margin-bottom: 2rem;}
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'best_model' not in st.session_state:
    st.session_state.best_model = None

# Title
st.markdown('<p class="main-header">🎯 Sales Prediction Machine Learning App</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
tab_selection = st.sidebar.radio("Select Tab:", 
                                  ["📤 Data Upload & EDA", 
                                   "🔧 Model Training", 
                                   "📊 Model Performance", 
                                   "🏆 Best Model Selection", 
                                   "📈 Feature Visualization", 
                                   "🔮 Predictions"])

# Helper Functions
@st.cache_data
def load_data(uploaded_file):
    return pd.read_csv(uploaded_file)

def preprocess_data(df):
    df_processed = df.copy()
    df_processed['num_sold'].fillna(df_processed['num_sold'].median(), inplace=True)
    df_processed['date'] = pd.to_datetime(df_processed['date'])
    df_processed['year'] = df_processed['date'].dt.year
    df_processed['month'] = df_processed['date'].dt.month
    df_processed['day'] = df_processed['date'].dt.day
    df_processed['day_of_week'] = df_processed['date'].dt.dayofweek
    df_processed['quarter'] = df_processed['date'].dt.quarter
    
    le_country = LabelEncoder()
    le_store = LabelEncoder()
    le_product = LabelEncoder()
    
    df_processed['country_encoded'] = le_country.fit_transform(df_processed['country'])
    df_processed['store_encoded'] = le_store.fit_transform(df_processed['store'])
    df_processed['product_encoded'] = le_product.fit_transform(df_processed['product'])
    
    return df_processed, le_country, le_store, le_product

def train_models(X_train, X_test, y_train, y_test):
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        results[name] = {
            'model': model,
            'train_r2': r2_score(y_train, y_pred_train),
            'test_r2': r2_score(y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'train_mae': mean_absolute_error(y_train, y_pred_train),
            'test_mae': mean_absolute_error(y_test, y_pred_test),
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test
        }
    return results

# TAB 1: Data Upload & EDA
if tab_selection == "📤 Data Upload & EDA":
    st.header("📤 Data Upload & Exploratory Data Analysis")
    
    uploaded_file = st.file_uploader("Upload your training CSV file", type=['csv'])
    
    if uploaded_file is not None:
        df = load_data(uploaded_file)
        st.session_state.df_original = df
        st.session_state.data_loaded = True
        
        st.success(f"✅ Data loaded successfully! Shape: {df.shape}")
        
        st.subheader("📋 Data Preview")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**First 10 rows:**")
            st.dataframe(df.head(10))
        with col2:
            st.write("**Last 10 rows:**")
            st.dataframe(df.tail(10))
        
        st.subheader("ℹ️ Dataset Information")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", df.shape[0])
        col2.metric("Total Columns", df.shape[1])
        col3.metric("Missing Values", df.isnull().sum().sum())
        col4.metric("Duplicates", df.duplicated().sum())
        
        st.write("**Column Details:**")
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes,
            'Non-Null Count': df.count(),
            'Null Count': df.isnull().sum(),
            'Unique Values': df.nunique()
        })
        st.dataframe(col_info)
        
        st.subheader("📊 Statistical Summary")
        st.dataframe(df.describe())
        
        if df.isnull().sum().sum() > 0:
            st.subheader("🔍 Missing Values Analysis")
            fig, ax = plt.subplots(figsize=(10, 5))
            missing_data = df.isnull().sum()[df.isnull().sum() > 0].sort_values(ascending=False)
            sns.barplot(x=missing_data.values, y=missing_data.index, palette='viridis', ax=ax)
            ax.set_xlabel('Number of Missing Values')
            ax.set_title('Missing Values by Column')
            st.pyplot(fig)
        
        st.subheader("📈 Numerical Features Distribution")
        if 'num_sold' in df.columns:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            axes[0].hist(df['num_sold'].dropna(), bins=50, color='teal', edgecolor='black')
            axes[0].set_xlabel('Number Sold')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Distribution of Number Sold')
            axes[0].grid(alpha=0.3)
            
            axes[1].boxplot(df['num_sold'].dropna(), vert=True)
            axes[1].set_ylabel('Number Sold')
            axes[1].set_title('Box Plot of Number Sold')
            axes[1].grid(alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        st.subheader("🏷️ Categorical Features Analysis")
        for col in ['country', 'store', 'product']:
            if col in df.columns:
                fig, ax = plt.subplots(figsize=(12, 5))
                value_counts = df[col].value_counts().head(15)
                sns.barplot(x=value_counts.values, y=value_counts.index, palette='magma', ax=ax)
                ax.set_xlabel('Count')
                ax.set_ylabel(col.capitalize())
                ax.set_title(f'Top 15 {col.capitalize()} Distribution')
                st.pyplot(fig)
        
        if 'date' in df.columns and 'num_sold' in df.columns:
            st.subheader("📅 Time Series Analysis")
            df_temp = df.copy()
            df_temp['date'] = pd.to_datetime(df_temp['date'])
            daily_sales = df_temp.groupby('date')['num_sold'].sum().reset_index()
            
            fig, ax = plt.subplots(figsize=(15, 5))
            ax.plot(daily_sales['date'], daily_sales['num_sold'], color='#1f77b4', linewidth=1)
            ax.set_xlabel('Date')
            ax.set_ylabel('Total Sales')
            ax.set_title('Daily Sales Over Time')
            ax.grid(alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
        
        st.subheader("🔥 Correlation Heatmap")
        df_processed, _, _, _ = preprocess_data(df)
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        correlation_matrix = df_processed[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', 
                    linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
        ax.set_title('Correlation Heatmap of Numerical Features')
        plt.tight_layout()
        st.pyplot(fig)

# TAB 2: Model Training
elif tab_selection == "🔧 Model Training":
    st.header("🔧 Model Training Process")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please upload data in the 'Data Upload & EDA' tab first!")
    else:
        df = st.session_state.df_original
        
        st.subheader("⚙️ Model Configuration")
        col1, col2 = st.columns(2)
        with col1:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
        with col2:
            random_state = st.number_input("Random State", 0, 100, 42)
        
        if st.button("🚀 Start Training Models", type="primary"):
            with st.spinner("Training models..."):
                df_processed, le_country, le_store, le_product = preprocess_data(df)
                st.session_state.encoders = {
                    'country': le_country,
                    'store': le_store,
                    'product': le_product
                }
                
                feature_cols = ['country_encoded', 'store_encoded', 'product_encoded', 
                               'year', 'month', 'day', 'day_of_week', 'quarter']
                X = df_processed[feature_cols]
                y = df_processed['num_sold']
                
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
                
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.feature_cols = feature_cols
                
                results = train_models(X_train, X_test, y_train, y_test)
                st.session_state.results = results
                st.session_state.models_trained = True
                
                st.success("✅ All models trained successfully!")
                
                st.subheader("📊 Training Summary")
                col1, col2, col3 = st.columns(3)
                col1.metric("Training Samples", len(X_train))
                col2.metric("Testing Samples", len(X_test))
                col3.metric("Models Trained", len(results))
                
                st.subheader("📈 Quick Results Overview")
                results_df = pd.DataFrame({
                    'Model': list(results.keys()),
                    'Train R²': [results[m]['train_r2'] for m in results.keys()],
                    'Test R²': [results[m]['test_r2'] for m in results.keys()],
                    'Test RMSE': [results[m]['test_rmse'] for m in results.keys()],
                    'Test MAE': [results[m]['test_mae'] for m in results.keys()]
                })
                st.dataframe(results_df.style.highlight_max(subset=['Train R²', 'Test R²'], color='lightgreen')
                                            .highlight_min(subset=['Test RMSE', 'Test MAE'], color='lightgreen'))

# TAB 3: Model Performance
elif tab_selection == "📊 Model Performance":
    st.header("📊 Model Performance Dashboard")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first!")
    else:
        results = st.session_state.results
        model_name = st.selectbox("Select Model:", list(results.keys()))
        model_results = results[model_name]
        
        st.subheader(f"📊 {model_name} - Performance Metrics")
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Train R²", f"{model_results['train_r2']:.4f}")
        col2.metric("Test R²", f"{model_results['test_r2']:.4f}")
        col3.metric("Train RMSE", f"{model_results['train_rmse']:.2f}")
        col4.metric("Test RMSE", f"{model_results['test_rmse']:.2f}")
        col5.metric("Train MAE", f"{model_results['train_mae']:.2f}")
        col6.metric("Test MAE", f"{model_results['test_mae']:.2f}")
        
        st.subheader("📈 Predictions vs Actual")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Training Set**")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(st.session_state.y_train, model_results['y_pred_train'], alpha=0.5, s=10, color='blue')
            ax.plot([st.session_state.y_train.min(), st.session_state.y_train.max()], 
                   [st.session_state.y_train.min(), st.session_state.y_train.max()], 'r--', lw=2)
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title(f'{model_name} - Training')
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        
        with col2:
            st.write("**Testing Set**")
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(st.session_state.y_test, model_results['y_pred_test'], alpha=0.5, s=10, color='green')
            ax.plot([st.session_state.y_test.min(), st.session_state.y_test.max()], 
                   [st.session_state.y_test.min(), st.session_state.y_test.max()], 'r--', lw=2)
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title(f'{model_name} - Testing')
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        
        st.subheader("📉 Residual Analysis")
        residuals_test = st.session_state.y_test - model_results['y_pred_test']
        
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(model_results['y_pred_test'], residuals_test, alpha=0.5, s=10, color='purple')
            ax.axhline(y=0, color='r', linestyle='--', lw=2)
            ax.set_xlabel('Predicted Values')
            ax.set_ylabel('Residuals')
            ax.set_title('Residual Plot')
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.hist(residuals_test, bins=50, color='orange', edgecolor='black', alpha=0.7)
            ax.set_xlabel('Residuals')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Residuals')
            ax.grid(alpha=0.3)
            st.pyplot(fig)

# TAB 4: Best Model Selection
elif tab_selection == "🏆 Best Model Selection":
    st.header("🏆 Best Model Selection")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first!")
    else:
        results = st.session_state.results
        
        st.subheader("📊 Model Comparison")
        comparison_df = pd.DataFrame({
            'Model': list(results.keys()),
            'Train R²': [results[m]['train_r2'] for m in results.keys()],
            'Test R²': [results[m]['test_r2'] for m in results.keys()],
            'Test RMSE': [results[m]['test_rmse'] for m in results.keys()],
            'Test MAE': [results[m]['test_mae'] for m in results.keys()],
            'Overfitting': [abs(results[m]['train_r2'] - results[m]['test_r2']) for m in results.keys()]
        })
        
        st.dataframe(comparison_df.style.highlight_max(subset=['Train R²', 'Test R²'], color='lightgreen')
                                        .highlight_min(subset=['Test RMSE', 'Test MAE', 'Overfitting'], color='lightgreen'))
        
        st.subheader("📊 Visual Comparison")
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            x_pos = np.arange(len(results))
            r2_scores = [results[m]['test_r2'] for m in results.keys()]
            bars = ax.bar(x_pos, r2_scores, color='steelblue', edgecolor='black')
            ax.set_ylabel('R² Score')
            ax.set_title('Test R² Comparison')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(list(results.keys()), rotation=45, ha='right')
            ax.grid(alpha=0.3, axis='y')
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height, f'{r2_scores[i]:.4f}',
                       ha='center', va='bottom', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            rmse_scores = [results[m]['test_rmse'] for m in results.keys()]
            bars = ax.bar(x_pos, rmse_scores, color='coral', edgecolor='black')
            ax.set_ylabel('RMSE')
            ax.set_title('Test RMSE Comparison')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(list(results.keys()), rotation=45, ha='right')
            ax.grid(alpha=0.3, axis='y')
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height, f'{rmse_scores[i]:.2f}',
                       ha='center', va='bottom', fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
        
        st.subheader("🎯 Best Model Selection")
        metric_choice = st.selectbox("Select criterion:", ['Test R²', 'Test RMSE', 'Test MAE'])
        
        if metric_choice == 'Test R²':
            best_model_name = max(results.keys(), key=lambda x: results[x]['test_r2'])
            best_value = results[best_model_name]['test_r2']
        elif metric_choice == 'Test RMSE':
            best_model_name = min(results.keys(), key=lambda x: results[x]['test_rmse'])
            best_value = results[best_model_name]['test_rmse']
        else:
            best_model_name = min(results.keys(), key=lambda x: results[x]['test_mae'])
            best_value = results[best_model_name]['test_mae']
        
        st.session_state.best_model = best_model_name
        st.success(f"🏆 **Best Model: {best_model_name}** ({metric_choice}: {best_value:.4f})")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Test R²", f"{results[best_model_name]['test_r2']:.4f}")
        col2.metric("Test RMSE", f"{results[best_model_name]['test_rmse']:.2f}")
        col3.metric("Test MAE", f"{results[best_model_name]['test_mae']:.2f}")

# TAB 5: Feature Visualization
elif tab_selection == "📈 Feature Visualization":
    st.header("📈 Feature Analysis")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first!")
    else:
        results = st.session_state.results
        model_name = st.selectbox("Select Model:", list(results.keys()))
        model = results[model_name]['model']
        
        if hasattr(model, 'feature_importances_'):
            st.subheader("🎯 Feature Importance")
            feature_importance = pd.DataFrame({
                'Feature': st.session_state.feature_cols,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(data=feature_importance, x='Importance', y='Feature', palette='viridis', ax=ax)
            ax.set_title(f'{model_name} - Feature Importance')
            plt.tight_layout()
            st.pyplot(fig)
            st.dataframe(feature_importance)
        
        elif hasattr(model, 'coef_'):
            st.subheader("📊 Model Coefficients")
            coef_df = pd.DataFrame({
                'Feature': st.session_state.feature_cols,
                'Coefficient': model.coef_
            }).sort_values('Coefficient', key=abs, ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ['green' if x > 0 else 'red' for x in coef_df['Coefficient']]
            sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette=colors, ax=ax)
            ax.set_title(f'{model_name} - Coefficients')
            ax.axvline(x=0, color='black', linestyle='--')
            plt.tight_layout()
            st.pyplot(fig)
            st.dataframe(coef_df)
        
        st.subheader("📊 Feature Distribution")
        df_processed, _, _, _ = preprocess_data(st.session_state.df_original)
        selected_feature = st.selectbox("Select Feature:", st.session_state.feature_cols)
        
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.hist(df_processed[selected_feature].dropna(), bins=30, color='teal', edgecolor='black', alpha=0.7)
            ax.set_xlabel(selected_feature)
            ax.set_ylabel('Frequency')
            ax.set_title(f'Distribution of {selected_feature}')
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        
        with col2:
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.boxplot(df_processed[selected_feature].dropna())
            ax.set_ylabel(selected_feature)
            ax.set_title(f'Box Plot of {selected_feature}')
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        
        st.subheader("🎯 Feature vs Target")
        fig, ax = plt.subplots(figsize=(12, 6))
        sample_size = min(5000, len(df_processed))
        sample_df = df_processed.sample(n=sample_size, random_state=42)
        ax.scatter(sample_df[selected_feature], sample_df['num_sold'], alpha=0.3, s=10, color='purple')
        ax.set_xlabel(selected_feature)
        ax.set_ylabel('num_sold')
        ax.set_title(f'{selected_feature} vs num_sold')
        ax.grid(alpha=0.3)
        st.pyplot(fig)

# TAB 6: Predictions
elif tab_selection == "🔮 Predictions":
    st.header("🔮 Predictions")
    
    if not st.session_state.models_trained:
        st.warning("⚠️ Please train models first!")
    else:
        if st.session_state.best_model:
            default_model = st.session_state.best_model
        else:
            default_model = list(st.session_state.results.keys())[0]
        
        model_name = st.selectbox("Choose Model:", list(st.session_state.results.keys()),
                                  index=list(st.session_state.results.keys()).index(default_model))
        model = st.session_state.results[model_name]['model']
        
        prediction_mode = st.radio("Mode:", ["Single Prediction", "Batch Prediction (CSV)"])
        
        if prediction_mode == "Single Prediction":
            st.subheader("📝 Enter Values")
            
            col1, col2 = st.columns(2)
            with col1:
                country = st.selectbox("Country:", st.session_state.df_original['country'].unique())
                store = st.selectbox("Store:", st.session_state.df_original['store'].unique())
                product = st.selectbox("Product:", st.session_state.df_original['product'].unique())
            
            with col2:
                year = st.number_input("Year", 2010, 2030, 2024)
                month = st.slider("Month", 1, 12, 6)
                day = st.slider("Day", 1, 31, 15)
                day_of_week = st.slider("Day of Week", 0, 6, 0)
                quarter = st.slider("Quarter", 1, 4, 2)
            
            if st.button("🔮 Predict", type="primary"):
                encoders = st.session_state.encoders
                try:
                    country_encoded = encoders['country'].transform([country])[0]
                    store_encoded = encoders['store'].transform([store])[0]
                    product_encoded = encoders['product'].transform([product])[0]
                    
                    input_data = np.array([[country_encoded, store_encoded, product_encoded,
                                          year, month, day, day_of_week, quarter]])
                    prediction = model.predict(input_data)[0]
                    
                    st.success(f"✅ **Predicted Sales: {prediction:.2f} units**")
                    
                    st.subheader("📋 Details")
                    pred_details = pd.DataFrame({
                        'Feature': ['Country', 'Store', 'Product', 'Year', 'Month', 'Day', 'Day of Week', 'Quarter'],
                        'Value': [country, store, product, year, month, day, day_of_week, quarter]
                    })
                    st.table(pred_details)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        else:
            st.subheader("📤 Upload Test CSV")
            uploaded_test = st.file_uploader("Upload Test CSV", type=['csv'])
            
            if uploaded_test is not None:
                test_df = pd.read_csv(uploaded_test)
                st.write("**Preview:**")
                st.dataframe(test_df.head(10))
                
                if st.button("🚀 Generate Predictions", type="primary"):
                    with st.spinner("Generating..."):
                        try:
                            test_processed, _, _, _ = preprocess_data(test_df)
                            X_test_batch = test_processed[st.session_state.feature_cols]
                            predictions = model.predict(X_test_batch)
                            test_df['predicted_num_sold'] = predictions
                            
                            st.success("✅ Done!")
                            st.subheader("📊 Results")
                            st.dataframe(test_df.head(20))
                            
                            st.subheader("📈 Summary")
                            col1, col2, col3, col4 = st.columns(4)
                            col1.metric("Total", len(predictions))
                            col2.metric("Mean", f"{predictions.mean():.2f}")
                            col3.metric("Min", f"{predictions.min():.2f}")
                            col4.metric("Max", f"{predictions.max():.2f}")
                            
                            fig, ax = plt.subplots(figsize=(12, 5))
                            ax.hist(predictions, bins=50, color='green', edgecolor='black', alpha=0.7)
                            ax.set_xlabel('Predicted Sales')
                            ax.set_ylabel('Frequency')
                            ax.set_title('Distribution of Predictions')
                            ax.grid(alpha=0.3)
                            st.pyplot(fig)
                            
                            csv = test_df.to_csv(index=False)
                            st.download_button("📥 Download CSV", csv, "predictions.csv", "text/csv")
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")

st.markdown("---")
st.markdown("<div style='text-align: center; color: gray;'><p>🎯 Sales Prediction ML App</p></div>", unsafe_allow_html=True)
