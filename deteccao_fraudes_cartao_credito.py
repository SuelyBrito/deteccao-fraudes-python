#------------------------#
# Coleta de Dados#       #
#------------------------#
import pandas as pd
import numpy as np

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)

#------------------------#
# Feature engineering    # 
#------------------------#
df["Amount_log"] = np.log1p(df["Amount"])

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

X = df.drop("Class", axis=1)
y = df["Class"]

#------------------------#
# Divisão treino/teste   #
#------------------------#

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

#------------------------#
# Regressão Logistica    #
#------------------------# 

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
y_prob_lr = lr.predict_proba(X_test)[:, 1]

#-------------------------------#
# Métricas (Recall e Precision) #
#-------------------------------#  
from sklearn.metrics import (
    recall_score,
    precision_score,
    classification_report
)

print("Recall:", recall_score(y_test, y_pred_lr))
print("Precision:", precision_score(y_test, y_pred_lr))

print(classification_report(y_test, y_pred_lr))

#------------#
# Curva ROC  #
#------------#

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

fpr, tpr, _ = roc_curve(y_test, y_prob_lr)
auc = roc_auc_score(y_test, y_prob_lr)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.show()

#-------------------------------#
#Precision-Recall Curve         #
#-------------------------------#  

from sklearn.metrics import precision_recall_curve

precision, recall, _ = precision_recall_curve(
    y_test,
    y_prob_lr
)

plt.figure(figsize=(8,6))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.show()

#----------#
# XGBoost  #
#----------#

from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)
y_prob_xgb = xgb.predict_proba(X_test)[:, 1]

#--------------#
#  Avaliação:  # 
#--------------# 

print("Recall:", recall_score(y_test, y_pred_xgb))
print("Precision:", precision_score(y_test, y_pred_xgb))

#--------------------------#
#SHAP (Explicabilidade)    #
#Explicação do XGBoost:    #
#--------------------------#

import shap

explainer = shap.TreeExplainer(xgb)

shap_values = explainer.shap_values(X_test)

#---------------------#
#Importância global:  #
#---------------------#

shap.summary_plot(
    shap_values,
    X_test
)

#---------------------------#
#Importância por variável:  #
#---------------------------#

shap.summary_plot(
    shap_values,
    X_test,
    plot_type="bar"
)

