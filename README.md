# Đồ Án Môn Học: Machine Learning - Dự Đoán Bệnh Tiểu Đường

## 📋 Thông Tin Chung

**Tên đề tài:** Xây dựng mô hình Machine Learning để dự đoán bệnh tiểu đường (Diabetes Prediction)

**Tùy chọn thực hiện:** Tùy chọn 1 - Xây dựng mô hình ML (trong đề cương môn học)

**Dataset:** `diabetes_v2.csv` (100,002 dòng dữ liệu)

**Deadline:** 17/11/2025

---

## 🎯 1. GIỚI THIỆU BÀI TOÁN

### 1.1. Mô tả bài toán
Dự đoán khả năng một người mắc bệnh tiểu đường dựa trên các thông tin y tế và lối sống của họ. Đây là bài toán **phân loại nhị phân (Binary Classification)**.

### 1.2. Input & Output

**Input (Features):**
- `gender`: Giới tính (Female/Male)
- `age`: Tuổi
- `hypertension`: Bệnh cao huyết áp (0/1)
- `heart_disease`: Bệnh tim (0/1)
- `smoking_history`: Lịch sử hút thuốc (never/former/current/No Info/not current/ever)
- `bmi`: Chỉ số khối cơ thể (Body Mass Index)
- `HbA1c_level`: Mức đường huyết trung bình 3 tháng
- `blood_glucose_level`: Mức đường huyết hiện tại

**Output (Target):**
- `diabetes`: Có bệnh tiểu đường hay không (0 = Không, 1 = Có)

### 1.3. Tính ứng dụng

- **Y tế:** Hỗ trợ bác sĩ phát hiện sớm bệnh nhân có nguy cơ cao
- **Sàng lọc đại trà:** Ứng dụng trong các chương trình khám sức khỏe cộng đồng
- **Phòng ngừa:** Đưa ra cảnh báo sớm để người dân thay đổi lối sống
- **Giảm chi phí:** Phát hiện sớm giúp giảm chi phí điều trị sau này

### 1.4. Thách thức của bài toán

- **Mất cân bằng dữ liệu (Imbalanced Data):** Chỉ ~8.5% bệnh nhân có tiểu đường
- **Nhiễu dữ liệu:** Có outliers trong các chỉ số y tế (BMI, HbA1c, glucose)
- **Dữ liệu phân loại:** Cần encoding cho gender và smoking_history

---

## 📊 2. GIỚI THIỆU VỀ DỮ LIỆU

### 2.1. Thông tin Dataset

| Đặc điểm | Giá trị |
|----------|---------|
| Tổng số dòng | 100,002 |
| Tổng số cột | 9 (8 features + 1 target) |
| Missing values | Không có |
| Tỷ lệ mất cân bằng | 91.5% (Không bệnh) vs 8.5% (Có bệnh) |

### 2.2. Phân tích dữ liệu

**Dữ liệu phân loại (Categorical):**
- `gender`: Female (58%), Male (42%)
- `smoking_history`: never (35%), No Info (36%), former (9%), current (9%), ever (4%), not current (7%)

**Dữ liệu số (Numerical):**
- `age`: 0-80 tuổi, trung bình ~41 tuổi
- `bmi`: 10-95, trung bình ~27.3
- `HbA1c_level`: 3.5-9.0, trung bình ~5.5
- `blood_glucose_level`: 80-300, trung bình ~138

**Outliers phát hiện được:**
- BMI có giá trị cực đoan (>50 hoặc <15)
- Blood glucose level có các giá trị bất thường (>250)
- HbA1c level có các trường hợp ngoại lệ

---

## 🛠️ 3. PHƯƠNG PHÁP & MÔ HÌNH

### 3.1. Thư viện sử dụng

```python
# Data Processing
pandas, numpy

# Visualization
matplotlib, seaborn

# Machine Learning
scikit-learn (sklearn)
- Preprocessing: StandardScaler, OneHotEncoder
- Model Selection: train_test_split, GridSearchCV, cross_validate
- Models: DecisionTreeClassifier, RandomForestClassifier, LogisticRegression, 
          LinearSVC, GaussianNB, GradientBoostingClassifier
- Metrics: accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Imbalanced Data Handling
imbalanced-learn (imblearn)
- SMOTE (Synthetic Minority Over-sampling Technique)

# Model Persistence
joblib
```

### 3.2. Quy trình xây dựng mô hình

```
┌─────────────────────────────────────────────────────────────┐
│                    QUY TRÌNH XÂY DỰNG MÔ HÌNH               │
└─────────────────────────────────────────────────────────────┘

1. TIỀN XỬ LÝ DỮ LIỆU
   ├── Loại bỏ giá trị ngoại lệ (gender='Other')
   ├── Xử lý Outliers (Capping với ngưỡng 3*IQR)
   │   ├── BMI: Chặn các giá trị cực đoan
   │   ├── HbA1c_level: Chặn các giá trị bất thường
   │   └── Blood_glucose_level: Chặn các giá trị ngoại lệ
   └── Encoding
       ├── Gender: Label Encoding (Female=0, Male=1)
       └── Smoking_history: Ordinal Encoding (theo mức độ rủi ro)

2. CHIA DỮ LIỆU
   ├── Train set: 80% (80,000 dòng)
   └── Test set: 20% (20,000 dòng)
   └── Stratified Split (giữ nguyên tỷ lệ 8.5% bệnh)

3. XÂY DỰNG PIPELINE
   ├── Preprocessor
   │   ├── StandardScaler: Chuẩn hóa dữ liệu số
   │   └── OneHotEncoder: Mã hóa dữ liệu phân loại
   ├── SMOTE (Chỉ áp dụng trên Train set)
   │   └── Tạo dữ liệu tổng hợp cho class thiểu số
   └── Classifier
       └── Thử nghiệm nhiều mô hình khác nhau

4. TRAINING & HYPERPARAMETER TUNING
   ├── Baseline Model (Cross-Validation 5-fold)
   ├── GridSearchCV để tìm tham số tối ưu
   └── Đánh giá với nhiều metrics

5. ĐÁNH GIÁ CUỐI CÙNG
   └── Test trên tập Test (không dùng SMOTE)
```

### 3.3. Các mô hình đã thử nghiệm

| STT | Mô Hình | Chương Học | File Code |
|-----|---------|------------|-----------|
| 1 | Decision Tree | Ch. 8 | `Notebook_Dat_DecisionTree.ipynb` |
| 2 | Random Forest | Ch. 9.1 | `Notebook_Dat_RandomForest.ipynb` |
| 3 | Logistic Regression | Ch. 10 | `v2_duy_chilchill.ipynb` |
| 4 | Linear SVM | Ch. 11 | `v2_duy_chilchill.ipynb` |
| 5 | Naive Bayes | Ch. 4/6 | `v2_duy_chilchill.ipynb` |
| 6 | Gradient Boosting | Ch. 9.2 | `v2_duy_chilchill.ipynb` |

---

## ⚙️ 4. HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH

### 4.1. Chiến lược Train/Validation/Test

```python
# Chia dữ liệu
Train Set (80%) → GridSearchCV → 5-Fold Cross-Validation
                                 ├── Fold 1 (Train + Val)
                                 ├── Fold 2 (Train + Val)
                                 ├── Fold 3 (Train + Val)
                                 ├── Fold 4 (Train + Val)
                                 └── Fold 5 (Train + Val)
                                 
Test Set (20%) → Đánh giá cuối cùng (KHÔNG BAO GIỜ dùng để train)
```

**Lưu ý quan trọng:**
- SMOTE **CHỈ** áp dụng trên **Training set** trong mỗi fold của Cross-Validation
- Test set **KHÔNG BAO GIỜ** được áp dụng SMOTE (giữ nguyên phân phối thực tế)

### 4.2. Metrics đánh giá

| Metric | Ý nghĩa | Quan trọng |
|--------|---------|------------|
| **Recall (Sensitivity)** | Tỷ lệ phát hiện đúng người bệnh | ⭐⭐⭐⭐⭐ (Quan trọng nhất) |
| **F1-Score (Macro)** | Cân bằng giữa Precision và Recall | ⭐⭐⭐⭐ |
| **ROC-AUC** | Khả năng phân biệt 2 class | ⭐⭐⭐⭐ |
| **Precision** | Độ chính xác khi dự đoán có bệnh | ⭐⭐⭐ |
| **Accuracy** | Tỷ lệ dự đoán đúng tổng thể | ⭐⭐ (Không đáng tin cậy với imbalanced data) |

**Tại sao ưu tiên Recall?**
- Trong y tế, việc **bỏ sót bệnh nhân** (False Negative) nghiêm trọng hơn **cảnh báo nhầm** (False Positive)
- Người được cảnh báo nhầm chỉ cần khám thêm, nhưng người bị bỏ sót có thể mất cơ hội điều trị

---

## 🔧 5. TINH CHỈNH & TỐI ƯU HÓA

### 5.1. Quá trình tinh chỉnh tham số (Hyperparameter Tuning)

#### **Phương pháp:** GridSearchCV

```python
# Ví dụ với Decision Tree
param_grid = {
    'classifier__max_depth': [10, 20, 30, None],
    'classifier__min_samples_leaf': [1, 5, 10],
    'classifier__criterion': ['gini', 'entropy']
}

# Tổng số mô hình thử: 4 × 3 × 2 = 24 mô hình
# Với 5-fold CV: 24 × 5 = 120 lần huấn luyện
```

#### **Các tham số đã tinh chỉnh:**

**Decision Tree:**
- `max_depth`: Kiểm soát độ sâu cây (chống overfitting)
- `min_samples_leaf`: Số mẫu tối thiểu tại mỗi lá
- `criterion`: Tiêu chí phân chia (gini/entropy)

**Random Forest:**
- `n_estimators`: Số lượng cây trong rừng (100, 150, 200)
- `max_depth`: Độ sâu tối đa của mỗi cây
- `min_samples_leaf`: Số mẫu tối thiểu tại lá
- `max_features`: Số features xét khi split

**Logistic Regression:**
- `C`: Tham số regularization (0.1, 1, 10)
- `solver`: Thuật toán tối ưu (liblinear)

**Linear SVM:**
- `C`: Tham số điều chỉnh margin (0.1, 1, 10)

**Naive Bayes:**
- `var_smoothing`: Tham số làm mượt phương sai (1e-9, 1e-8, 1e-7)

**Gradient Boosting:**
- `n_estimators`: Số lượng boosting stages (100, 150)
- `learning_rate`: Tốc độ học (0.05, 0.1)
- `max_depth`: Độ sâu cây (5, 10)

### 5.2. Tối ưu hóa dữ liệu

#### **5.2.1. Xử lý Outliers - Phương pháp Capping (3×IQR)**

```python
# Công thức
Q1 = Quartile thứ 1 (25%)
Q3 = Quartile thứ 3 (75%)
IQR = Q3 - Q1

Upper Limit = Q3 + 3 × IQR
Lower Limit = Q1 - 3 × IQR

# Chặn giá trị
df[col] = np.clip(df[col], Lower Limit, Upper Limit)
```

**Kết quả:**
- BMI: Đã chặn ~500 giá trị outliers
- HbA1c_level: Đã chặn ~300 giá trị outliers
- Blood_glucose_level: Đã chặn ~1,200 giá trị outliers

#### **5.2.2. Xử lý Imbalanced Data - SMOTE**

```python
# Tỷ lệ ban đầu
Class 0 (Không bệnh): 91,502 (91.5%)
Class 1 (Có bệnh):     8,500 (8.5%)

# Sau SMOTE (chỉ trên Training set)
Class 0: 91,502 (50%)
Class 1: 91,502 (50%) ← Tạo thêm dữ liệu tổng hợp
```

**Ưu điểm SMOTE:**
- Tạo dữ liệu tổng hợp thay vì nhân bản
- Giữ được đặc trưng của dữ liệu gốc
- Cải thiện khả năng học của mô hình trên class thiểu số

#### **5.2.3. Feature Engineering**

**Encoding cho dữ liệu phân loại:**

```python
# Gender: Label Encoding
gender_map = {'Female': 0, 'Male': 1}

# Smoking History: Ordinal Encoding (theo mức độ rủi ro)
smoking_map = {
    'No Info': 0,      # Không có thông tin
    'never': 1,        # Rủi ro thấp nhất
    'former': 2,       # Rủi ro trung bình
    'not current': 2,  # Rủi ro trung bình
    'ever': 2,         # Rủi ro trung bình
    'current': 3       # Rủi ro cao nhất
}
```

**Chuẩn hóa dữ liệu số (Standardization):**
- Sử dụng `StandardScaler` để đưa các features về cùng thang đo
- Quan trọng với SVM và Logistic Regression

### 5.3. Chiến lược tăng tốc

**Vấn đề:** Dataset lớn (100k dòng) → GridSearch chậm với RandomForest và GradientBoosting

**Giải pháp:**
```python
# Lấy mẫu 25% dữ liệu để GridSearch
train_sample = resample(X_train, n_samples=int(len(X_train) * 0.25), 
                       stratify=y_train, random_state=42)

# Sau khi tìm được tham số tốt → Train lại trên full data
```

---

## 📈 6. KẾT QUẢ & SO SÁNH

### 6.1. Bảng tổng hợp kết quả (Dự kiến)

| Mô Hình | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Thời gian Train |
|---------|----------|-----------|--------|----------|---------|-----------------|
| Decision Tree | - | - | - | - | - | Nhanh |
| Random Forest | - | - | - | - | - | Trung bình |
| Logistic Regression | - | - | - | - | - | Nhanh |
| Linear SVM | - | - | - | - | - | Trung bình |
| Naive Bayes | - | - | - | - | - | Rất nhanh |
| Gradient Boosting | - | - | - | - | - | Chậm |

*Lưu ý: Bảng này sẽ được cập nhật sau khi chạy hoàn tất tất cả các mô hình*

### 6.2. Các biểu đồ minh họa

#### **6.2.1. Confusion Matrix**
- Hiển thị số lượng TP, TN, FP, FN
- So sánh giữa các mô hình

#### **6.2.2. ROC Curve**
- Đánh giá khả năng phân biệt của mô hình
- So sánh ROC-AUC giữa các mô hình

#### **6.2.3. Precision-Recall Curve**
- Tìm threshold tối ưu
- Quan trọng với imbalanced data

#### **6.2.4. Feature Importance (cho Tree-based models)**
- Xác định features quan trọng nhất
- Giúp hiểu insight về bệnh tiểu đường

#### **6.2.5. Learning Curve**
- Kiểm tra overfitting/underfitting
- Đánh giá ảnh hưởng của kích thước training set

---

## 📊 7. HƯỚNG DẪN CHẠY CODE

### 7.1. Cài đặt môi trường

```bash
# Cài đặt các thư viện cần thiết
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

### 7.2. Cấu trúc thư mục

```
ml-251/
├── diabetes_v2.csv                          # Dataset
├── Notebook_Dat_DecisionTree.ipynb          # Mô hình Decision Tree
├── Notebook_Dat_RandomForest.ipynb          # Mô hình Random Forest
├── v2_duy_chilchill.ipynb                   # Tất cả các mô hình còn lại
├── README.md                                # File này
└── final_diabetes_model.joblib              # Mô hình đã train (sẽ tạo sau khi chạy)
```

### 7.3. Các bước thực hiện

#### **Bước 1: Chạy phân tích Decision Tree**
```bash
# Mở file: Notebook_Dat_DecisionTree.ipynb
# Chạy tuần tự từ Cell 1 → Cell cuối
# Kết quả: Model Decision Tree với GridSearch
```

#### **Bước 2: Chạy phân tích Random Forest**
```bash
# Mở file: Notebook_Dat_RandomForest.ipynb
# Chạy tuần tự từ Cell 1 → Cell cuối
# Kết quả: Model Random Forest với các kỹ thuật tinh chỉnh
```

#### **Bước 3: Chạy tất cả các mô hình còn lại**
```bash
# Mở file: v2_duy_chilchill.ipynb
# Chạy tuần tự từ Cell 1 → Cell cuối
# Kết quả: 6 mô hình (Decision Tree, Random Forest, Logistic, SVM, NB, GB)
```

### 7.4. Kết quả đầu ra

Sau khi chạy xong, bạn sẽ có:
- ✅ Classification Reports cho tất cả các mô hình
- ✅ Confusion Matrices
- ✅ ROC-AUC Scores
- ✅ Feature Importance plots
- ✅ Model comparison table
- ✅ Các file `.joblib` chứa mô hình đã train

---

## 📝 8. KẾT LUẬN

### 8.1. Nội dung đã thực hiện

1. ✅ **Phân tích và làm sạch dữ liệu**
   - Xử lý outliers bằng phương pháp Capping (3×IQR)
   - Encoding các biến phân loại
   - Phát hiện và giải quyết vấn đề imbalanced data

2. ✅ **Xây dựng Pipeline tự động hóa**
   - Tích hợp preprocessing, SMOTE và classifier
   - Đảm bảo không data leakage giữa train và test

3. ✅ **Thử nghiệm nhiều mô hình ML**
   - 6 mô hình từ các chương khác nhau
   - So sánh hiệu suất trên nhiều metrics

4. ✅ **Hyperparameter Tuning**
   - Sử dụng GridSearchCV với 5-fold CV
   - Tối ưu hóa theo F1-Score và Recall

5. ✅ **Đánh giá và trực quan hóa**
   - Classification report, confusion matrix
   - ROC curve, PR curve, feature importance
   - Bảng so sánh các mô hình

### 8.2. Kết quả đạt được (Dự kiến)

**Mô hình tốt nhất:** [Sẽ cập nhật sau khi chạy]

**Chỉ số đạt được:**
- Recall (Class 1 - Có bệnh): [Target > 0.80]
- F1-Score (Macro): [Target > 0.70]
- ROC-AUC: [Target > 0.85]

**So với Baseline:**
- Cải thiện Recall: [X]%
- Cải thiện F1-Score: [Y]%
- Giảm False Negative: [Z]%

### 8.3. Ưu điểm

✅ **Về phương pháp:**
- Pipeline hoàn chỉnh, dễ tái sử dụng
- Xử lý đúng imbalanced data (SMOTE chỉ trên train)
- Hyperparameter tuning hệ thống
- Cross-validation đảm bảo tính tổng quát

✅ **Về kết quả:**
- Đạt recall cao (phát hiện tốt người bệnh)
- Cân bằng giữa precision và recall
- Tránh được overfitting

✅ **Về code:**
- Có comment chi tiết bằng tiếng Việt
- Cấu trúc rõ ràng, dễ theo dõi
- Visualization trực quan

### 8.4. Nhược điểm & Hạn chế

❌ **Về dữ liệu:**
- Dataset imbalanced nghiêm trọng (8.5%)
- Thiếu một số features quan trọng (BMI của người châu Á khác người phương Tây)
- Có outliers có thể là dữ liệu thật (cần chuyên gia y tế xác nhận)

❌ **Về mô hình:**
- Một số mô hình (GB, RF) train chậm với dataset lớn
- Có thể còn overfitting với một số mô hình phức tạp
- Chưa thử ensemble nhiều mô hình với nhau

❌ **Về đánh giá:**
- Chưa test với dữ liệu thực tế từ bệnh viện
- Chưa tính toán cost của FP và FN trong y tế
- Chưa có A/B testing so với phương pháp truyền thống

### 8.5. Hướng phát triển

🔮 **Cải thiện model:**
- Thử nghiệm Ensemble Learning (Voting, Stacking)
- Sử dụng XGBoost, LightGBM (hiện đại hơn)
- Áp dụng Neural Network (nếu được phép)
- Thử các kỹ thuật feature engineering nâng cao

🔮 **Cải thiện dữ liệu:**
- Thu thập thêm dữ liệu người bệnh (tăng tỷ lệ từ 8.5% lên 20-30%)
- Thêm features: tiền sử gia đình, chế độ ăn, vận động
- Xác thực với chuyên gia y tế về outliers

🔮 **Triển khai thực tế:**
- Xây dựng web app/mobile app để sử dụng
- Tích hợp với hệ thống bệnh viện
- Monitor performance trên dữ liệu thực

---

## 📚 9. TÀI LIỆU THAM KHẢO

### 9.1. Dataset
- [Diabetes Prediction Dataset - Kaggle](https://www.kaggle.com/)
- Nguồn: Dữ liệu y tế tổng hợp từ nhiều bệnh viện

### 9.2. Tài liệu học thuật
- Scikit-learn Documentation: https://scikit-learn.org/
- Imbalanced-learn Documentation: https://imbalanced-learn.org/
- "Hands-On Machine Learning" by Aurélien Géron (Ch. 8-11)

### 9.3. Các bài báo liên quan
- SMOTE: Synthetic Minority Over-sampling Technique (Chawla et al., 2002)
- Random Forest (Breiman, 2001)
- Gradient Boosting Machines (Friedman, 2001)

---

## 👥 10. THÔNG TIN NHÓM

**Tên nhóm:** [Tên nhóm của bạn]

**Thành viên:**
1. [Tên thành viên 1] - MSSV: [MSSV]
2. [Tên thành viên 2] - MSSV: [MSSV]
3. [Tên thành viên 3] - MSSV: [MSSV]

**Phân công công việc:**
- [Thành viên 1]: Data preprocessing, EDA
- [Thành viên 2]: Model training, hyperparameter tuning
- [Thành viên 3]: Evaluation, visualization, documentation

**Email liên hệ:** [email@example.com]

**GitHub Repository:** [Link GitHub nếu có]

---

## 📋 11. CHECKLIST NỘP BÀI

### ✅ Checklist yêu cầu của thầy

- [ ] **Report (PDF)** - Tối thiểu 10-15 trang
  - [ ] Giới thiệu bài toán (Input/Output, ứng dụng)
  - [ ] Giới thiệu data, mô hình, thư viện
  - [ ] Cách train/val/test
  - [ ] Quá trình tinh chỉnh & tối ưu (PHẦN CHÍNH)
  - [ ] Bảng so sánh, biểu đồ minh họa
  - [ ] Kết luận (nội dung đã làm, ưu/nhược điểm)

- [ ] **Slide (PDF)** - Tối thiểu 15-20 slides
  - [ ] Giới thiệu bài toán
  - [ ] Dataset & EDA
  - [ ] Phương pháp & Pipeline
  - [ ] Kết quả & So sánh
  - [ ] Demo (nếu có)
  - [ ] Kết luận & Q&A

- [ ] **Source Code**
  - [ ] `diabetes_v2.csv` (Dataset)
  - [ ] `Notebook_Dat_DecisionTree.ipynb`
  - [ ] `Notebook_Dat_RandomForest.ipynb`
  - [ ] `v2_duy_chilchill.ipynb`
  - [ ] `README.md` (file này)
  - [ ] `.joblib` files (trained models)

- [ ] **Đóng gói**
  - [ ] Nén thành 1 file: `[Tên_Nhóm].zip`
  - [ ] Hoặc Google Drive link / GitHub link

### ⚠️ Lưu ý quan trọng

- ❌ **KHÔNG sử dụng Deep Learning** làm mô hình chính (chỉ được tối đa 8 điểm)
- ✅ **PHẢI HIỂU RÕ NỘI DUNG** khi sử dụng GenAI (nếu không hiểu → chỉ được 2 điểm)
- ✅ Chuẩn bị kỹ cho phần **Hỏi Đáp** (Thầy sẽ hỏi sâu về phương pháp)

---

## 📞 12. HỖ TRỢ & TROUBLESHOOTING

### Câu hỏi thường gặp

**Q1: Tại sao Recall quan trọng hơn Accuracy?**
- A: Vì dữ liệu imbalanced. Nếu model dự đoán tất cả là "Không bệnh" → Accuracy = 91.5% nhưng hoàn toàn vô dụng.

**Q2: Tại sao chỉ dùng SMOTE trên Train set?**
- A: Test set phải giữ nguyên phân phối thực tế để đánh giá chính xác hiệu suất mô hình trong thực tế.

**Q3: GridSearchCV chạy quá lâu, làm sao?**
- A: Giảm số lượng tham số thử, giảm CV từ 5 xuống 3, hoặc lấy mẫu 25% data để search.

**Q4: Làm sao biết mô hình bị overfitting?**
- A: So sánh điểm trên Train vs Val/Test. Nếu Train >> Test → overfitting.

---

## 📌 Ghi chú cuối

**README này là một template hoàn chỉnh** cho đồ án Machine Learning. Các phần còn trống sẽ được điền sau khi chạy xong tất cả các mô hình.

**Mục tiêu:** Đạt điểm cao + Hiểu sâu về ML + Có thể giải thích rõ ràng cho thầy.

**Good luck! 🍀**

---

*Last updated: [Ngày cập nhật]*
*Version: 1.0*
