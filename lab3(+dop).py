import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

path = kagglehub.dataset_download("lorenzozoppelletto/financial-risk-for-loan-approval")
df = pd.read_csv(f"{path}/Loan.csv")

print("Первые 5 строк:")
print(df.head())

#СОЗДАНИЕ ПРОПУСКОВ
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_missing = int(0.05 * len(df))  # 5% строк

for col in num_cols:
    missing_indices = np.random.choice(df.index, size=num_missing, replace=False)
    df.loc[missing_indices, col] = np.nan

print(f"✅ Внесено ~{num_missing} пропусков в {len(num_cols)} числовых колонках.")

# Выбираем несколько числовых колонок и превращаем их в строки
cols_to_str = ['EducationLevel', 'EmploymentStatus']  # Пример — если они есть

for col in cols_to_str:
    if col in df.columns:
        df[col] = df[col].astype(str).apply(lambda x: x if pd.notna(x) else "Unknown")

print(f"✅ Колонки {cols_to_str} преобразованы в строковые.")

# Увеличим значения в нескольких числовых колонках, чтобы нарушить нормализацию
scale_cols = ['AnnualIncome', 'LoanAmount']

for col in scale_cols:
    if col in df.columns:
        df[col] *= 1000  # Увеличиваем масштаб, чтобы потом применить нормализацию

print(f"✅ Признаки {scale_cols} искусственно масштабированы.")

#ПАЙПЛАЙН
plt.figure(figsize=(6, 4))
sns.countplot(x='LoanApproved', data=df)
plt.title('Распределение целевой переменной LoanApproved')
plt.xlabel('Loan Approved (0: No, 1: Yes)')
plt.show()

plt.figure(figsize=(12, 6))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
plt.title('Тепловая карта пропущенных значений')
plt.show()

num_cols_after = df.select_dtypes(include=[np.number]).columns.tolist()
if 'LoanApproved' in num_cols_after:
    num_cols_after.remove('LoanApproved')

df[num_cols_after].hist(bins=20, figsize=(14, 10))
plt.suptitle('Распределение числовых признаков')
plt.tight_layout()
plt.show()

cat_cols = df.select_dtypes(include=['object']).columns.tolist()

if len(cat_cols) == 0:
    print("Все данные уже числовые.")
else:
    print(f"Найдены категориальные признаки: {cat_cols}. Применяем One-Hot Encoding")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    print(f"Форма после кодирования: {df.shape}")

missing = df.isnull().sum()
missing_cols = missing[missing > 0].index.tolist()

if len(missing_cols) == 0:
    print("Пропуски отсутствуют.")
else:
    print(f"Найдены пропуски в столбцах: {missing_cols}")
    for col in missing_cols:
        if df[col].dtype in ['float64', 'int64']:
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print("Пропуски заполнены.")

target = 'LoanApproved'
X = df.drop(target, axis=1)
y = df[target]

if np.isclose(X.mean().mean(), 0, atol=0.01) and np.isclose(X.std().mean(), 1, atol=0.01):
    print("Признаки уже нормализованы.")
    X_scaled_df = X
else:
    print("Признаки не нормализованы. Применяем StandardScaler")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    print("Признаки стандартизированы.")

final_df = pd.concat([X_scaled_df, y.reset_index(drop=True)], axis=1)

print("Финальный датасет!")
print(final_df.shape)
print(final_df.head())