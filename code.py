"""
Vancomycin Nephrotoxicity Prediction Pipeline

This module implements a machine learning pipeline for predicting vancomycin-associated 
nephrotoxicity using clinical data from MIMIC-IV database. The pipeline includes data 
preprocessing, feature selection, model training, evaluation, and uncertainty quantification.

Author: Research Team
Date: 2025
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from typing import Tuple, Dict, List, Any

# Machine Learning Libraries
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_curve, auc, roc_auc_score, accuracy_score, f1_score, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.base import clone

# External ML Libraries
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
import shap

# Statistical Analysis
from scipy.stats import ttest_ind, norm, rv_discrete
from pydream.parameters import SampledParam

# Visualization and ALE
from PyALE import ale

# Google Cloud
from google.cloud import bigquery

# Configure warnings and pandas display options
warnings.filterwarnings("ignore")
pd.set_option('display.width', 500)
pd.set_option('display.max_columns', None)


class GoogleCloudDataLoader:
    """Handle Google Cloud BigQuery data loading and queries."""
    
    def __init__(self, credentials_path: str, project_id: str):
        """Initialize Google Cloud client.
        
        Args:
            credentials_path: Path to service account key file
            project_id: Google Cloud project ID
        """
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_path
        self.client = bigquery.Client()
        self.project_id = project_id
        
    def list_datasets(self) -> None:
        """List available datasets in the project."""
        datasets = list(self.client.list_datasets(project=self.project_id))
        if datasets:
            print("Datasets in project:")
            for dataset in datasets:
                print(f" - {dataset.dataset_id}")
        else:
            print("No datasets found.")
    
    def execute_query(self, query: str) -> pd.DataFrame:
        """Execute BigQuery and return results as DataFrame.
        
        Args:
            query: SQL query string
            
        Returns:
            DataFrame with query results
        """
        return self.client.query(query).to_dataframe()


class DataPreprocessor:
    """Handle data preprocessing including cleaning and feature engineering."""
    
    
    def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.3, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split data into train and test sets.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of data for testing
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    
    def preprocess_data(X_train: pd.DataFrame, X_test: pd.DataFrame, 
                       y_train: pd.Series, missing_threshold: float = 0.5) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Preprocess training and test data.
        
        Args:
            X_train: Training features
            X_test: Test features  
            y_train: Training target
            missing_threshold: Threshold for feature removal based on missing values
            
        Returns:
            Tuple of preprocessed (X_train, X_test)
        """
        # Remove features with high missing rate
        missing_ratio = X_train.isnull().mean()
        cols_to_keep = missing_ratio[missing_ratio <= missing_threshold].index.tolist()
        
        X_train = X_train[cols_to_keep]
        X_test = X_test[cols_to_keep]
        
        # Separate numeric and categorical features
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Impute numeric features
        imputer = SimpleImputer(strategy='mean')
        X_train_num = pd.DataFrame(
            imputer.fit_transform(X_train[numeric_cols]),
            columns=numeric_cols,
            index=X_train.index
        )
        X_test_num = pd.DataFrame(
            imputer.transform(X_test[numeric_cols]),
            columns=numeric_cols,
            index=X_test.index
        )
        
        # Handle categorical features
        y_train = y_train.rename('target')
        for col in categorical_cols:
            values = X_train[col].dropna().unique()
            if len(values) == 0:
                continue
                
            # Calculate predictive score for each category
            scores = []
            for v in values:
                mask = (X_train[col] == v)
                if mask.sum() == 0:
                    continue
                p1 = y_train[mask].mean()
                score = abs(2 * p1 - 1)
                scores.append((v, score))
            
            if not scores:
                continue
                
            # Select best category and create binary feature
            best_value, _ = sorted(scores, key=lambda x: x[1], reverse=True)[0]
            X_train_num[col] = (X_train[col] == best_value).astype(int)
            X_test_num[col] = (X_test[col] == best_value).astype(int)
        
        # Validate no missing values remain
        if X_train_num.isnull().values.any():
            raise ValueError("NaN values still exist in X_train after preprocessing.")
        if X_test_num.isnull().values.any():
            raise ValueError("NaN values still exist in X_test after preprocessing.")
            
        return X_train_num, X_test_num


class FeatureSelector:
    """Handle feature selection using statistical and ML-based methods."""
    
    
    def select_features(X_train: pd.DataFrame, y_train: pd.Series, 
                       num_primary: int = 30, num_secondary: int = 15) -> List[str]:
        """Select features using two-stage selection process.
        
        Args:
            X_train: Training features
            y_train: Training target
            num_primary: Number of features for primary selection
            num_secondary: Number of features for final selection
            
        Returns:
            List of selected feature names
        """
        # Primary selection using statistical tests
        selector = SelectKBest(score_func=f_classif, k=num_primary)
        X_new = selector.fit_transform(X_train, y_train)
        selected_features = X_train.columns[selector.get_support()].tolist()
        
        # Secondary selection using Random Forest importance
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train[selected_features], y_train)
        importances = pd.Series(model.feature_importances_, index=selected_features).sort_values(ascending=False)
        top_features = importances.head(num_secondary).index.tolist()
        
        return top_features


class StatisticalAnalyzer:
    """Perform statistical analysis and comparisons."""
    
    
    def format_p_value(p: float) -> str:
        """Format p-value for display.
        
        Args:
            p: P-value
            
        Returns:
            Formatted p-value string
        """
        return "< 0.001" if p < 0.001 else f"{p:.3f}"
    
    
    def statistical_analysis(cls, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                           y: pd.Series) -> Tuple[str, str]:
        """Perform statistical analysis comparing groups and datasets.
        
        Args:
            X_train: Training features
            X_test: Test features
            y: Target variable
            
        Returns:
            Tuple of (train_vs_test_latex, group_comparison_latex)
        """
        # Train vs Test comparison
        train_test_results = []
        for col in X_train.columns:
            train_values = X_train[col].dropna()
            test_values = X_test[col].dropna()
            
            train_mean = train_values.mean()
            train_std = train_values.std()
            test_mean = test_values.mean()
            test_std = test_values.std()
            
            stat, p = ttest_ind(train_values, test_values, equal_var=False)
            
            train_test_results.append((
                col.replace('_', '\\_'),
                f"{train_mean:.2f} ({train_std:.2f})",
                f"{test_mean:.2f} ({test_std:.2f})",
                cls.format_p_value(p)
            ))
        
        train_test_table = pd.DataFrame(train_test_results, 
                                      columns=['Feature', 'Train Mean(SD)', 'Test Mean(SD)', 'P-value'])
        
        # Group comparison (y=0 vs y=1)
        group_results = []
        for col in X_train.columns:
            group0 = X_train[y == 0][col].dropna()
            group1 = X_train[y == 1][col].dropna()
            
            group0_mean = group0.mean()
            group0_std = group0.std()
            group1_mean = group1.mean()
            group1_std = group1.std()
            
            stat, p = ttest_ind(group0, group1, equal_var=False)
            
            group_results.append((
                col.replace('_', '\\_'),
                f"{group0_mean:.2f} ({group0_std:.2f})",
                f"{group1_mean:.2f} ({group1_std:.2f})",
                cls.format_p_value(p)
            ))
        
        group_table = pd.DataFrame(group_results, 
                                 columns=['Feature', 'Group 0 Mean(SD)', 'Group 1 Mean(SD)', 'P-value'])
        
        def append_hline(latex_str: str) -> str:
            """Add horizontal lines to LaTeX table."""
            lines = latex_str.splitlines()
            processed = [line + r" \hline" if line.endswith(r"\\") else line for line in lines]
            return "\n".join(processed)
        
        train_latex = append_hline(train_test_table.to_latex(index=False, escape=False))
        group_latex = append_hline(group_table.to_latex(index=False, escape=False))
        
        return train_latex, group_latex


class ModelTrainer:
    """Handle model training and evaluation."""
    
    
    def apply_smote(X_train: pd.DataFrame, y_train: pd.Series, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply SMOTE for handling class imbalance.
        
        Args:
            X_train: Training features
            y_train: Training target
            random_state: Random state for reproducibility
            
        Returns:
            Tuple of resampled (X_train, y_train)
        """
        smote = SMOTE(random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        return X_resampled, y_resampled
    
    
    def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Train multiple ML models.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Dictionary of trained models
        """
        models = {
            'CatBoost': CatBoostClassifier(
                iterations=2000,
                learning_rate=0.005,
                depth=8,
                verbose=0,
                random_state=42
            ),
            'LightGBM': LGBMClassifier(
                n_estimators=2000,
                learning_rate=0.005,
                max_depth=8,
                random_state=42,
                verbose=-1
            ),
            'XGBoost': XGBClassifier(
                n_estimators=2000,
                learning_rate=0.005,
                max_depth=8,
                random_state=42,
                eval_metric='logloss'
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=500,
                max_depth=10,
                random_state=42
            ),
            'LogisticRegression': LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        }
        
        trained_models = {}
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            trained_models[name] = model
            print(f"{name} training completed")
        
        return trained_models
    
    
    def evaluate_models_auroc(models: Dict[str, Any], X_test: pd.DataFrame, 
                             y_test: pd.Series) -> None:
        """Evaluate models using AUROC.
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test target
        """
        print("Model Evaluation (AUROC):")
        print("-" * 40)
        
        for name, model in models.items():
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            auroc = roc_auc_score(y_test, y_pred_proba)
            print(f"{name:<20}: {auroc:.4f}")


class UncertaintyQuantifier:
    """Handle uncertainty quantification using DREAM algorithm."""
    
    def __init__(self):
        """Initialize uncertainty quantifier."""
        self._cached_model = None
        self._cached_feature_names = None
        self._cached_target = None
    
    def dream_likelihood(self, theta: List[float]) -> float:
        """Likelihood function for DREAM algorithm.
        
        Args:
            theta: Parameter vector
            
        Returns:
            Log-likelihood value
        """
        try:
            input_dict = dict(zip(self._cached_feature_names, theta))
            df = pd.DataFrame([input_dict])
            pred = self._cached_model.predict_proba(df)[0][1]
            
            if not np.isfinite(pred):
                return -np.inf
                
            if self._cached_target is None:
                return pred
            else:
                return -((pred - self._cached_target) ** 2) * 100
                
        except Exception as e:
            print(f"Likelihood error: {e}")
            return -1e10
    
    def setup_feature_priors(self, feature_names: List[str]) -> List[SampledParam]:
        """Setup feature priors for DREAM sampling.
        
        Args:
            feature_names: List of feature names
            
        Returns:
            List of SampledParam objects for priors
        """
        # Define priors based on clinical knowledge and data distribution
        prior_params = {
            'Phosphate': (4.13, 1.31),
            'apsiii': (60.44, 23.89),
            'Magnesium': (2.16, 0.32),
            'Lactate': (2.58, 1.83),
            'PTT': (43.62, 17.64),
            'Anion_Gap': (15.23, 3.96),
            'Platelet_Count': (183.31, 110.30),
            'Arterial_Base_Excess': (-2.21, 3.96),
            'Richmond_RAS_Scale': (-1.65, 1.50),
            'White_Blood_Cells': (13.52, 7.72),
            'Glucose': (149.55, 52.59),
            'Mean_Airway_Pressure': (11.17, 3.69),
            'Total_Bilirubin': (3.28, 6.08),
            'AST': (496.48, 1427.11),
            'Age': (62.47, 13.55),
            'Braden_Mobility': (2.25, 0.59),
            'ED_duration': (3.36, 5.68),
            'Charlson_Comorbidity_Index': (5.24, 2.75)
        }
        
        feature_priors = []
        for feature in feature_names:
            if feature in prior_params:
                loc, scale = prior_params[feature]
                feature_priors.append(SampledParam(norm, loc=loc, scale=scale))
            else:
                # Default prior for unknown features
                feature_priors.append(SampledParam(norm, loc=0, scale=1))
        
        return feature_priors


class ALEAnalyzer:
    """Handle Accumulated Local Effects (ALE) analysis."""
    
    class ALEModelWrapper:
        """Wrapper class for models to ensure compatibility with ALE."""
        
        def __init__(self, model):
            """Initialize wrapper.
            
            Args:
                model: ML model with predict method
            """
            self.model = model
        
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            """Predict using wrapped model.
            
            Args:
                X: Input features
                
            Returns:
                Predictions
            """
            if hasattr(self.model, "predict"):
                return self.model.predict(X)
            else:
                raise ValueError("The provided model does not have a predict method.")
    
    
    def plot_ale_explanations_grid(cls, df: pd.DataFrame, model: Any, 
                                  feature_list: List[str], cols: int = 2) -> None:
        """Generate ALE plots for features in a grid layout.
        
        Args:
            df: Input dataset
            model: Trained model
            feature_list: List of feature names to plot
            cols: Number of columns in the grid
        """
        import math
        
        model = cls.ALEModelWrapper(model)
        
        # Encode categorical variables
        df_encoded = df.copy()
        for col in df_encoded.columns:
            if df_encoded[col].dtype == 'object':
                df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col])
        
        # Setup plot grid
        n_features = len(feature_list)
        rows = math.ceil(n_features / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 4))
        axes = axes.flatten()
        
        # Generate ALE plots
        for i, feature in enumerate(feature_list):
            print(f"Generating ALE for: {feature}")
            ax = axes[i]
            
            # Check if feature is binary
            unique_vals = df_encoded[feature].dropna().unique()
            is_binary = set(unique_vals).issubset({0, 1}) and len(unique_vals) <= 2
            
            ale(
                X=df_encoded,
                model=model,
                feature=[feature],
                include_CI=True,
                plot=True,
                ax=ax,
                fig=fig,
                feature_type='categorical' if is_binary else 'auto',
                grid_size=2 if is_binary else 10
            )
            
            ax.set_title(f"ALE Plot: {feature}", fontsize=12)
            ax.set_xlabel("Feature Value")
            ax.set_ylabel("ALE")
        
        # Remove unused subplots
        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        
        plt.tight_layout()
        plt.show()


class VancomycinNephrotoxicityPipeline:
    """Main pipeline class for vancomycin nephrotoxicity prediction."""
    
    def __init__(self, credentials_path: str, project_id: str):
        """Initialize pipeline.
        
        Args:
            credentials_path: Path to Google Cloud credentials
            project_id: Google Cloud project ID
        """
        self.data_loader = GoogleCloudDataLoader(credentials_path, project_id)
        self.preprocessor = DataPreprocessor()
        self.feature_selector = FeatureSelector()
        self.analyzer = StatisticalAnalyzer()
        self.trainer = ModelTrainer()
        self.uq = UncertaintyQuantifier()
        self.ale_analyzer = ALEAnalyzer()
        
        # Pipeline state
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.selected_features = None
        self.trained_models = None
    
    def load_data(self) -> None:
        """Load and prepare data from BigQuery."""
        # Define queries
        query_features = """
        SELECT hadm_id AS id, activity as event, value 
        FROM temp_cad.age
        UNION ALL
        SELECT hadm_id AS id, activity as event, value 
        FROM temp_cad.charlson
        UNION ALL
        SELECT hadm_id AS id, activity as event, value 
        FROM temp_cad.chartevents_selected
        UNION ALL
        SELECT hadm_id AS id, activity as event, value 
        FROM temp_cad.ed_duration
        UNION ALL
        SELECT hadm_id AS id, activity as event, value 
        FROM temp_cad.labevents_selected
        UNION ALL
        SELECT hadm_id AS id, activity as event, value 
        FROM temp_cad.inputevents_selected
        """
        
        query_target = """
        SELECT hadm_id AS id, 'readmission' as event, inhospital_death as value 
        FROM temp_cad.target
        """
        
        # Load data
        print("Loading feature data...")
        X_all = self.data_loader.execute_query(query_features)
        
        print("Loading target data...")
        y_data = self.data_loader.execute_query(query_target)
        
        # Process features
        X_all_grouped = X_all.groupby(['id', 'event'])['value'].mean().reset_index()
        X_pivot = X_all_grouped.pivot(index='id', columns='event', values='value').reset_index()
        
        # Process target
        y_renamed = y_data[['id', 'value']].rename(columns={'value': 'target'})
        
        # Merge and prepare final dataset
        final_df = pd.merge(X_pivot, y_renamed, on='id', how='inner')
        self.X = final_df.drop(columns=['id', 'target'])
        self.y = final_df['target']
        
        print(f"Dataset loaded: {self.X.shape}")
        
        # Check for outlier values
        outlier_count = (self.X == 999999).sum().sum()
        print(f"Found {outlier_count} outlier values (999999) in the dataset")
    
    def preprocess(self) -> None:
        """Preprocess data including train/test split and cleaning."""
        print("Splitting data...")
        self.X_train, self.X_test, self.y_train, self.y_test = self.preprocessor.split_data(self.X, self.y)
        
        print("Preprocessing features...")
        self.X_train, self.X_test = self.preprocessor.preprocess_data(
            self.X_train, self.X_test, self.y_train
        )
        
        print(f"Preprocessed data shapes - Train: {self.X_train.shape}, Test: {self.X_test.shape}")
    
    def select_features(self) -> None:
        """Perform feature selection."""
        print("Selecting features...")
        self.selected_features = self.feature_selector.select_features(
            self.X_train, self.y_train, num_primary=30, num_secondary=15
        )
        
        print(f"Selected {len(self.selected_features)} features:")
        for feature in self.selected_features:
            print(f"  - {feature}")
    
    def train_models(self, use_smote: bool = True) -> None:
        """Train ML models.
        
        Args:
            use_smote: Whether to apply SMOTE for class balancing
        """
        X_train_final = self.X_train[self.selected_features]
        X_test_final = self.X_test[self.selected_features]
        
        if use_smote:
            print("Applying SMOTE...")
            X_train_final, y_train_final = self.trainer.apply_smote(X_train_final, self.y_train)
            print(f"After SMOTE - Train shape: {X_train_final.shape}")
        else:
            y_train_final = self.y_train
        
        print("Training models...")
        self.trained_models = self.trainer.train_models(X_train_final, y_train_final)
        
        print("Evaluating models...")
        self.trainer.evaluate_models_auroc(self.trained_models, X_test_final, self.y_test)
    
    def run_pipeline(self, use_smote: bool = True) -> None:
        """Run the complete pipeline.
        
        Args:
            use_smote: Whether to apply SMOTE for class balancing
        """
        print("=" * 50)
        print("Vancomycin Nephrotoxicity Prediction Pipeline")
        print("=" * 50)
        
        self.load_data()
        self.preprocess()
        self.select_features()
        self.train_models(use_smote=use_smote)
        
        print("\nPipeline completed successfully!")


# Example usage and configuration
def main():
    """Main function to run the pipeline."""
    # Configuration
    CREDENTIALS_PATH = "/path/to/your/credentials.json"
    PROJECT_ID = "your-project-id"
    
    # Initialize and run pipeline
    pipeline = VancomycinNephrotoxicityPipeline(CREDENTIALS_PATH, PROJECT_ID)
    pipeline.run_pipeline(use_smote=True)


if __name__ == "__main__":
    main()