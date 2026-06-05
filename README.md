# deteccao-fraudes-python


# 💳 Detecção de Fraudes em Transações com Machine Learning

## 📌 Objetivo

Desenvolver modelos de Machine Learning capazes de identificar transações fraudulentas de cartão de crédito em uma base altamente desbalanceada, avaliando desempenho e interpretabilidade dos resultados.

---

## 🚀 Tecnologias Utilizadas

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* XGBoost
* SHAP (Explainable AI)

---

## 📊 Dataset

Base pública de transações de cartão de crédito disponibilizada pelo TensorFlow.
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

Características:
* 284.807 transações 
* 30 atributos preditivos
* Transações legítimas e fraudulentas
* Dados previamente anonimizados
* Forte desbalanceamento entre as classes
* As variáveis V1 a V28 são componentes obtidas por PCA (Principal Component Analysis) para preservar a privacidade dos dados originais.

Variável alvo:

* `Class = 0` → Transação legítima
* `Class = 1` → Fraude

---

## 🔍 Etapas do Projeto

### 1. Preparação dos Dados

* Importação da base
* Verificação de inconsistências
* Análise da distribuição das classes

### 2. Treinamento dos Modelos

Foram avaliados dois modelos:

#### Regressão Logística

Utilizada como modelo baseline para comparação.

#### XGBoost

Modelo baseado em Gradient Boosting, amplamente utilizado em problemas de classificação e detecção de fraudes.

---

## 📈 Métricas Utilizadas

Como a base é altamente desbalanceada, foram utilizadas métricas mais adequadas do que simples acurácia.

### Recall

Avalia a capacidade do modelo em identificar fraudes reais.

### Precision

Mede quantas das transações classificadas como fraude realmente eram fraudes.

### ROC-AUC

Avalia a capacidade geral de separação entre classes.

### Precision-Recall Curve

Especialmente importante em cenários com poucos exemplos positivos.

---

## 🧠 Explainable AI com SHAP

Para aumentar a interpretabilidade do modelo XGBoost foi utilizada a biblioteca SHAP.

O SHAP permite:

* Identificar variáveis mais influentes;
* Explicar previsões individuais;
* Melhorar a transparência do modelo.

---

## 📷 Resultados

### Curva ROC
<img width="741" height="591" alt="curvaroc" src="https://github.com/user-attachments/assets/efc39a75-1abb-432d-94f3-a046b296e18f" />

<img width="768" height="597" alt="roc_logistic_regression" src="https://github.com/user-attachments/assets/b9b199a8-4623-45cb-843e-d2672bf11996" />


### Precision-Recall Curve

<img width="739" height="544" alt="precision_recall_curves" src="https://github.com/user-attachments/assets/e2c272cb-1780-4deb-9c0a-91a9c23d2203" />

### SHAP Summary Plot
### Figura 1

<img width="1366" height="655" alt="shape" src="https://github.com/user-attachments/assets/320238ed-ddad-463f-8de8-455243bdfe54" />

### Figura 1 – Importância global das variáveis calculada pelo método SHAP. Os pontos representam observações individuais. A cor indica o valor da variável (azul = baixo, vermelho = alto). Valores SHAP positivos aumentam a probabilidade de classificação como fraude, enquanto valores negativos reduzem essa probabilidade. 

### Figura 2
<img width="1296" height="639" alt="mean(shape value)" src="https://github.com/user-attachments/assets/32827e32-13d8-49d0-9114-54673ce2a61a" />

### Figura 2 - Gráfico de importância global das características utilizando SHAP. O valor médio absoluto de SHAP mede a magnitude da contribuição de cada variável para as previsões do modelo, independentemente da direção do efeito. Variáveis com maiores valores apresentam maior influência na classificação de transações fraudulentas.
---

## ▶️ Como Executar

### Instalar dependências

```bash
pip install pandas numpy matplotlib scikit-learn xgboost shap
```

### Executar

```bash
python deteccao_fraudes_cartao_credito.py
```

---

## 📂 Estrutura do Projeto

```text
deteccao-fraudes-python/
│
├── credit_card_fraud_detection.py
├── README.md
├── requirements.txt
├── images/
│   ├── roc_curve.png
│   ├── precision_recall_curve.png
│   └── shap_summary.png
```

---

## 👩‍💻 Autora

**Suely de Brito Barbosa**

Projeto desenvolvido para estudos de Análise de Dados da DIO- Accenture.
