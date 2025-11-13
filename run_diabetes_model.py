#!/usr/bin/env python3
"""
Diabetes Prediction Model Runner
================================

Script để chạy mô hình dự đoán bệnh tiểu đường trên máy local.

Yêu cầu:
- Python 3.8+
- Cài đặt: pip install -r requirements.txt
- Dataset: diabetes_v2.csv trong cùng thư mục
- Model: diabetes_model.joblib (sẽ được tạo từ training script)

Cách sử dụng:
python run_diabetes_model.py

Tác giả: ML-251 Project
Ngày: 2025-11-08
"""

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Set style cho plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class DiabetesPredictor:
    """
    Class để dự đoán bệnh tiểu đường với giải thích AI.

    Từ góc nhìn BÁC SĨ:
    - Ưu tiên Recall cao (phát hiện bệnh nhân có nguy cơ)
    - Cung cấp xác suất và ngưỡng có thể điều chỉnh
    - Giải thích dựa trên features y tế

    Từ góc nhìn BỆNH NHÂN:
    - Output dễ hiểu, không gây hoang mang
    - Thông tin về độ tin cậy của dự đoán
    - Khuyến nghị thăm khám thay vì chẩn đoán

    Từ góc nhìn CHUYÊN GIA AI:
    - Model robust, không overfitting
    - Explainability với SHAP
    - Performance metrics chi tiết
    - Xử lý imbalanced data đúng cách
    """

    def __init__(self, model_path='diabetes_model.joblib', threshold=0.3):
        """
        Khởi tạo predictor.

        Args:
            model_path: Đường dẫn đến file model đã train
            threshold: Ngưỡng để phân loại (mặc định 0.3 cho recall cao)
        """
        self.model_path = model_path
        self.threshold = threshold
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.explainer = None

        # Mapping cho categorical features
        self.gender_map = {'Female': 0, 'Male': 1}
        self.smoking_map = {
            'No Info': 0,      # Không có thông tin
            'never': 1,        # Rủi ro thấp nhất
            'former': 2,       # Rủi ro trung bình
            'not current': 2,  # Rủi ro trung bình
            'ever': 2,         # Rủi ro trung bình
            'current': 3       # Rủi ro cao nhất
        }

    def load_model(self):
        """Load trained model và scaler."""
        try:
            model_data = joblib.load(self.model_path)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            print(f"✅ Đã load model từ {self.model_path}")
            print(f"   - Features: {len(self.feature_names)}")
            print(f"   - Threshold: {self.threshold}")

            # Khởi tạo SHAP explainer
            self.explainer = shap.TreeExplainer(self.model)
            print("   - SHAP explainer ready")

        except FileNotFoundError:
            print(f"❌ Không tìm thấy file model: {self.model_path}")
            print("   Vui lòng chạy training script trước: python train_diabetes_model.py")
            return False
        except Exception as e:
            print(f"❌ Lỗi khi load model: {e}")
            return False

        return True

    def preprocess_input(self, data):
        """
        Tiền xử lý dữ liệu input.

        Args:
            data: dict hoặc pandas DataFrame với features

        Returns:
            numpy array đã preprocess
        """
        if isinstance(data, dict):
            # Chuyển dict thành DataFrame
            df = pd.DataFrame([data])
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise ValueError("Data phải là dict hoặc pandas DataFrame")

        # Encode categorical features
        df['gender_encoded'] = df['gender'].map(self.gender_map)
        df['smoking_history_encoded'] = df['smoking_history'].map(self.smoking_map)

        # Drop original categorical columns
        df = df.drop(['gender', 'smoking_history'], axis=1)

        # Đảm bảo có đủ features
        expected_features = ['age', 'hypertension', 'heart_disease', 'bmi',
                           'HbA1c_level', 'blood_glucose_level',
                           'gender_encoded', 'smoking_history_encoded']

        for feature in expected_features:
            if feature not in df.columns:
                raise ValueError(f"Thiếu feature: {feature}")

        # Sắp xếp theo thứ tự
        df = df[expected_features]

        # Scale numerical features
        numerical_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        df[numerical_features] = self.scaler.transform(df[numerical_features])

        return df.values

    def predict_with_explanation(self, data, return_shap=True):
        """
        Dự đoán với giải thích chi tiết.

        Args:
            data: dict với thông tin bệnh nhân
            return_shap: có trả về SHAP values không

        Returns:
            dict với prediction, probability, explanation
        """
        if self.model is None:
            if not self.load_model():
                return None

        # Preprocess
        X = self.preprocess_input(data)

        # Predict probability
        proba = self.model.predict_proba(X)[0]
        prob_diabetes = proba[1]

        # Predict với threshold
        prediction = 1 if prob_diabetes >= self.threshold else 0

        # Tạo explanation
        explanation = self._generate_explanation(data, prob_diabetes, prediction)

        result = {
            'prediction': prediction,
            'probability': prob_diabetes,
            'threshold_used': self.threshold,
            'risk_level': self._get_risk_level(prob_diabetes),
            'recommendation': self._get_recommendation(prediction, prob_diabetes),
            'explanation': explanation
        }

        # Thêm SHAP nếu yêu cầu
        if return_shap:
            shap_values = self.explainer.shap_values(X)[1][0]  # Class 1
            result['shap_values'] = dict(zip(self.feature_names, shap_values))
            result['feature_importance'] = self._get_top_features(shap_values)

        return result

    def _generate_explanation(self, data, prob, prediction):
        """Tạo giải thích bằng tiếng Việt cho bác sĩ/bệnh nhân."""
        explanation = []

        # Phân tích các yếu tố rủi ro
        risk_factors = []

        if data['age'] > 45:
            risk_factors.append(f"Tuổi cao ({data['age']} tuổi)")
        if data['bmi'] > 25:
            risk_factors.append(f"BMI cao ({data['bmi']})")
        if data['HbA1c_level'] > 6.5:
            risk_factors.append(f"HbA1c cao ({data['HbA1c_level']})")
        if data['blood_glucose_level'] > 140:
            risk_factors.append(f"Đường huyết cao ({data['blood_glucose_level']})")
        if data['hypertension'] == 1:
            risk_factors.append("Có tiền sử cao huyết áp")
        if data['heart_disease'] == 1:
            risk_factors.append("Có tiền sử bệnh tim")
        if self.smoking_map.get(data['smoking_history'], 0) >= 2:
            risk_factors.append("Lịch sử hút thuốc")

        explanation.append(f"Xác suất mắc tiểu đường: {prob:.1%}")

        if prediction == 1:
            explanation.append("⚠️  Kết quả: Có nguy cơ cao mắc tiểu đường")
            if risk_factors:
                explanation.append(f"Yếu tố rủi ro: {', '.join(risk_factors)}")
        else:
            explanation.append("✅ Kết quả: Nguy cơ thấp")
            if risk_factors:
                explanation.append(f"Có một số yếu tố rủi ro nhưng tổng thể vẫn ở mức thấp: {', '.join(risk_factors)}")

        return explanation

    def _get_risk_level(self, prob):
        """Phân loại mức độ rủi ro."""
        if prob < 0.2:
            return "Rất thấp"
        elif prob < 0.4:
            return "Thấp"
        elif prob < 0.6:
            return "Trung bình"
        elif prob < 0.8:
            return "Cao"
        else:
            return "Rất cao"

    def _get_recommendation(self, prediction, prob):
        """Đưa ra khuyến nghị."""
        if prediction == 1:
            return "Khuyến nghị: Thăm khám bác sĩ chuyên khoa nội tiết để được tư vấn và xét nghiệm chi tiết."
        else:
            return "Khuyến nghị: Duy trì lối sống lành mạnh, kiểm tra sức khỏe định kỳ 6 tháng/lần."

    def _get_top_features(self, shap_values, top_n=5):
        """Lấy top features quan trọng nhất."""
        feature_importance = list(zip(self.feature_names, shap_values))
        feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)
        return feature_importance[:top_n]

    def evaluate_model(self, test_data_path='diabetes_v2.csv'):
        """
        Đánh giá model trên tập test (cho chuyên gia AI).

        Args:
            test_data_path: Đường dẫn đến file test data
        """
        try:
            # Load test data
            df = pd.read_csv(test_data_path)

            # Preprocess
            X_test = self.preprocess_input(df.drop('diabetes', axis=1))
            y_test = df['diabetes'].values

            # Predict
            y_pred_proba = self.model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba >= self.threshold).astype(int)

            # Metrics
            print("\n" + "="*60)
            print("📊 ĐÁNH GIÁ MODEL (Test Set)")
            print("="*60)

            print(f"Threshold sử dụng: {self.threshold}")
            print(f"Số mẫu test: {len(y_test)}")
            print(f"Tỷ lệ dương tính thực tế: {y_test.mean():.1%}")

            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, target_names=['Không bệnh', 'Có bệnh']))

            print(".3f")
            print(".3f")

            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Không bệnh', 'Có bệnh'],
                       yticklabels=['Không bệnh', 'Có bệnh'])
            plt.title(f'Confusion Matrix (Threshold = {self.threshold})')
            plt.ylabel('Thực tế')
            plt.xlabel('Dự đoán')
            plt.tight_layout()
            plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.show()

            print("
✅ Đã lưu confusion matrix: confusion_matrix.png"
        except Exception as e:
            print(f"❌ Lỗi khi đánh giá: {e}")

def main():
    """Main function để demo model."""
    print("🩺 DIABETES PREDICTION MODEL")
    print("="*50)

    # Khởi tạo predictor
    predictor = DiabetesPredictor(threshold=0.3)  # Threshold thấp để ưu tiên recall

    # Load model
    if not predictor.load_model():
        return

    # Ví dụ dự đoán cho một bệnh nhân
    sample_patient = {
        'gender': 'Female',
        'age': 55,
        'hypertension': 1,
        'heart_disease': 0,
        'smoking_history': 'former',
        'bmi': 28.5,
        'HbA1c_level': 7.2,
        'blood_glucose_level': 160
    }

    print("\n👤 THÔNG TIN BỆNH NHÂN MẪU:")
    for key, value in sample_patient.items():
        print(f"   {key}: {value}")

    # Dự đoán
    result = predictor.predict_with_explanation(sample_patient)

    if result:
        print("\n🔍 KẾT QUẢ DỰ ĐOÁN:")
        print(f"   - Dự đoán: {'Có nguy cơ' if result['prediction'] == 1 else 'Nguy cơ thấp'}")
        print(".1%")
        print(f"   - Mức độ rủi ro: {result['risk_level']}")
        print(f"   - Khuyến nghị: {result['recommendation']}")

        print("\n📋 GIẢI THÍCH:")
        for exp in result['explanation']:
            print(f"   {exp}")

        if 'feature_importance' in result:
            print("\n🔬 TOP 5 FEATURES QUAN TRỌNG NHẤT:")
            for i, (feature, shap_val) in enumerate(result['feature_importance'], 1):
                impact = "tăng rủi ro" if shap_val > 0 else "giảm rủi ro"
                print(".3f")

    # Đánh giá model
    print("\n" + "="*50)
    user_input = input("Bạn có muốn đánh giá model trên tập test không? (y/n): ")
    if user_input.lower() == 'y':
        predictor.evaluate_model()

    print("\n🎯 HƯỚNG DẪN SỬ DỤNG:")
    print("1. Thay đổi thông tin bệnh nhân trong sample_patient")
    print("2. Chạy lại script để dự đoán")
    print("3. Có thể tích hợp vào web app hoặc API")
    print("4. Threshold có thể điều chỉnh để cân bằng precision/recall")

if __name__ == "__main__":
    main()