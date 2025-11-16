import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class AnomalyDetector:
    def __init__(self):
        self.scaler = StandardScaler()
        self.isolation_forest = None
        self.one_class_svm = None
        self.autoencoder = None

    def generate_data_with_anomalies(self, n_normal=900, n_anomalies=100):
        """Generate synthetic data with anomalies"""
        print("\n📊 Generating dataset with anomalies...")

        np.random.seed(42)

        # Normal data (multi-feature transactions)
        normal_amount = np.random.normal(100, 30, n_normal)
        normal_frequency = np.random.normal(5, 2, n_normal)
        normal_time = np.random.uniform(6, 22, n_normal)  # Business hours
        normal_location = np.random.normal(0, 1, n_normal)

        normal_data = np.column_stack([
            normal_amount,
            normal_frequency,
            normal_time,
            normal_location
        ])
        normal_labels = np.zeros(n_normal)

        # Anomalous data
        anomaly_amount = np.random.uniform(500, 1000, n_anomalies)  # Unusually high amounts
        anomaly_frequency = np.random.uniform(20, 50, n_anomalies)  # High frequency
        anomaly_time = np.random.uniform(0, 6, n_anomalies)  # Unusual hours
        anomaly_location = np.random.normal(5, 2, n_anomalies)  # Different location

        anomaly_data = np.column_stack([
            anomaly_amount,
            anomaly_frequency,
            anomaly_time,
            anomaly_location
        ])
        anomaly_labels = np.ones(n_anomalies)

        # Combine data
        X = np.vstack([normal_data, anomaly_data])
        y = np.concatenate([normal_labels, anomaly_labels])

        # Shuffle
        shuffle_idx = np.random.permutation(len(X))
        X = X[shuffle_idx]
        y = y[shuffle_idx]

        df = pd.DataFrame(X, columns=['amount', 'frequency', 'time_of_day', 'location_deviation'])
        df['is_anomaly'] = y

        print(f"✓ Generated {len(df)} transactions")
        print(f"✓ Normal transactions: {n_normal}")
        print(f"✓ Anomalous transactions: {n_anomalies}")
        print(f"✓ Anomaly rate: {n_anomalies / len(df):.1%}")

        return df

    def isolation_forest_detection(self, X, contamination=0.1):
        """Anomaly detection using Isolation Forest"""
        print(f"\n🌲 Running Isolation Forest (contamination={contamination})...")

        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )

        predictions = self.isolation_forest.fit_predict(X)
        # Convert -1 (anomaly) to 1, and 1 (normal) to 0
        predictions = (predictions == -1).astype(int)

        scores = self.isolation_forest.score_samples(X)

        print("✓ Isolation Forest completed")

        return predictions, scores

    def one_class_svm_detection(self, X, nu=0.1):
        """Anomaly detection using One-Class SVM"""
        print(f"\n🎯 Running One-Class SVM (nu={nu})...")

        self.one_class_svm = OneClassSVM(
            nu=nu,
            kernel='rbf',
            gamma='auto'
        )

        predictions = self.one_class_svm.fit_predict(X)
        # Convert -1 (anomaly) to 1, and 1 (normal) to 0
        predictions = (predictions == -1).astype(int)

        scores = self.one_class_svm.score_samples(X)

        print("✓ One-Class SVM completed")

        return predictions, scores

    def build_autoencoder(self, input_dim):
        """Build autoencoder for anomaly detection"""
        # Encoder
        encoder_input = layers.Input(shape=(input_dim,))
        encoded = layers.Dense(8, activation='relu')(encoder_input)
        encoded = layers.Dense(4, activation='relu')(encoded)
        encoded = layers.Dense(2, activation='relu')(encoded)

        # Decoder
        decoded = layers.Dense(4, activation='relu')(encoded)
        decoded = layers.Dense(8, activation='relu')(decoded)
        decoded = layers.Dense(input_dim, activation='linear')(decoded)

        # Autoencoder model
        autoencoder = keras.Model(encoder_input, decoded)

        autoencoder.compile(
            optimizer='adam',
            loss='mse'
        )

        return autoencoder

    def autoencoder_detection(self, X_train, X_test, epochs=50):
        """Anomaly detection using Autoencoder"""
        print(f"\n🤖 Training Autoencoder (epochs={epochs})...")

        self.autoencoder = self.build_autoencoder(X_train.shape[1])

        # Train only on normal data
        history = self.autoencoder.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=32,
            validation_split=0.1,
            verbose=0
        )

        # Calculate reconstruction error
        reconstructions = self.autoencoder.predict(X_test, verbose=0)
        mse = np.mean(np.power(X_test - reconstructions, 2), axis=1)

        # Determine threshold (95th percentile)
        threshold = np.percentile(mse, 95)
        predictions = (mse > threshold).astype(int)

        print("✓ Autoencoder training completed")
        print(f"✓ Reconstruction error threshold: {threshold:.4f}")

        return predictions, mse, history

    def statistical_detection(self, X):
        """Statistical anomaly detection using Z-score"""
        print("\n📊 Running Statistical Detection (Z-score)...")

        z_scores = np.abs(stats.zscore(X))
        predictions = (z_scores > 3).any(axis=1).astype(int)

        print("✓ Statistical detection completed")

        return predictions

    def evaluate_method(self, y_true, y_pred, method_name):
        """Evaluate detection method"""
        print(f"\n{'='*60}")
        print(f"{method_name} Performance")
        print(f"{'='*60}")
        print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly']))

        if len(np.unique(y_pred)) > 1:
            auc = roc_auc_score(y_true, y_pred)
            print(f"ROC-AUC Score: {auc:.4f}")
            return auc
        return 0

    def plot_anomaly_visualizations(self, df, iso_pred, svm_pred, ae_pred):
        """Visualize anomaly detection results"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Actual anomalies
        scatter1 = axes[0, 0].scatter(df['amount'], df['frequency'],
                                      c=df['is_anomaly'], cmap='coolwarm', alpha=0.6, s=50)
        axes[0, 0].set_title('Actual Anomalies', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Transaction Amount')
        axes[0, 0].set_ylabel('Frequency')
        plt.colorbar(scatter1, ax=axes[0, 0], label='Is Anomaly')

        # Isolation Forest
        scatter2 = axes[0, 1].scatter(df['amount'], df['frequency'],
                                      c=iso_pred, cmap='coolwarm', alpha=0.6, s=50)
        axes[0, 1].set_title('Isolation Forest Detection', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Transaction Amount')
        axes[0, 1].set_ylabel('Frequency')
        plt.colorbar(scatter2, ax=axes[0, 1], label='Predicted Anomaly')

        # One-Class SVM
        scatter3 = axes[1, 0].scatter(df['amount'], df['frequency'],
                                      c=svm_pred, cmap='coolwarm', alpha=0.6, s=50)
        axes[1, 0].set_title('One-Class SVM Detection', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Transaction Amount')
        axes[1, 0].set_ylabel('Frequency')
        plt.colorbar(scatter3, ax=axes[1, 0], label='Predicted Anomaly')

        # Autoencoder
        scatter4 = axes[1, 1].scatter(df['amount'], df['frequency'],
                                      c=ae_pred, cmap='coolwarm', alpha=0.6, s=50)
        axes[1, 1].set_title('Autoencoder Detection', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Transaction Amount')
        axes[1, 1].set_ylabel('Frequency')
        plt.colorbar(scatter4, ax=axes[1, 1], label='Predicted Anomaly')

        plt.tight_layout()
        plt.savefig('anomaly_detection_results.png', dpi=300, bbox_inches='tight')
        print("\n✓ Anomaly visualizations saved")
        plt.show()

    def plot_confusion_matrices(self, y_true, iso_pred, svm_pred, ae_pred):
        """Plot confusion matrices for all methods"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Isolation Forest
        cm1 = confusion_matrix(y_true, iso_pred)
        sns.heatmap(cm1, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False)
        axes[0].set_title('Isolation Forest', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Actual')
        axes[0].set_xlabel('Predicted')

        # One-Class SVM
        cm2 = confusion_matrix(y_true, svm_pred)
        sns.heatmap(cm2, annot=True, fmt='d', cmap='Greens', ax=axes[1], cbar=False)
        axes[1].set_title('One-Class SVM', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Actual')
        axes[1].set_xlabel('Predicted')

        # Autoencoder
        cm3 = confusion_matrix(y_true, ae_pred)
        sns.heatmap(cm3, annot=True, fmt='d', cmap='Oranges', ax=axes[2], cbar=False)
        axes[2].set_title('Autoencoder', fontsize=12, fontweight='bold')
        axes[2].set_ylabel('Actual')
        axes[2].set_xlabel('Predicted')

        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("✓ Confusion matrices saved")
        plt.show()

    def run_pipeline(self):
        """Execute anomaly detection pipeline"""
        print("\n" + "="*60)
        print("Anomaly Detection Pipeline")
        print("="*60)

        # Generate data
        df = self.generate_data_with_anomalies(900, 100)

        # Prepare features
        X = df.drop('is_anomaly', axis=1).values
        y = df['is_anomaly'].values

        # Scale data
        X_scaled = self.scaler.fit_transform(X)

        # Split for autoencoder (train on normal data only)
        normal_indices = y == 0
        X_train = X_scaled[normal_indices]
        X_test = X_scaled

        # Run detection methods
        iso_pred, iso_scores = self.isolation_forest_detection(X_scaled, contamination=0.1)
        svm_pred, svm_scores = self.one_class_svm_detection(X_scaled, nu=0.1)
        ae_pred, ae_scores, ae_history = self.autoencoder_detection(X_train, X_test, epochs=50)

        # Evaluate methods
        iso_auc = self.evaluate_method(y, iso_pred, "Isolation Forest")
        svm_auc = self.evaluate_method(y, svm_pred, "One-Class SVM")
        ae_auc = self.evaluate_method(y, ae_pred, "Autoencoder")

        # Visualizations
        print("\n📈 Generating visualizations...")
        self.plot_anomaly_visualizations(df, iso_pred, svm_pred, ae_pred)
        self.plot_confusion_matrices(y, iso_pred, svm_pred, ae_pred)

        # Save results
        results_df = df.copy()
        results_df['iso_forest_pred'] = iso_pred
        results_df['svm_pred'] = svm_pred
        results_df['autoencoder_pred'] = ae_pred
        results_df.to_csv('anomaly_detection_results.csv', index=False)
        print("\n✓ Results saved to 'anomaly_detection_results.csv'")

        # Summary
        print("\n" + "="*60)
        print("Method Performance Summary")
        print("="*60)
        summary = pd.DataFrame({
            'Method': ['Isolation Forest', 'One-Class SVM', 'Autoencoder'],
            'ROC-AUC': [iso_auc, svm_auc, ae_auc]
        })
        print(summary.to_string(index=False))

        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60 + "\n")

if __name__ == "__main__":
    detector = AnomalyDetector()
    detector.run_pipeline()
