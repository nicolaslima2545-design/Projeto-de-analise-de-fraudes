# Projeto de analise de fraudes

# Detecção de fraudes em transações com cartão de crédito

Projeto em Python para classificar transações como normais ou fraudulentas. O código e os resultados estão em [`Projeto_1.ipynb`](Projeto_1.ipynb).

## O problema

A base tem 284.807 transações, e apenas cerca de 0,17% são fraudes. Com tanto desbalanceamento, a acurácia engana: no primeiro conjunto de teste (85.443 transações, 148 fraudes), um modelo que respondesse sempre “não é fraude” teria 99,83% de acurácia sem detectar nada.

Por isso a avaliação olha para a classe de fraude:

- **Recall:** das fraudes que existiam, quantas foram detectadas.
- **Precisão:** dos alertas emitidos, quantos eram fraude.
- **F1:** média harmônica entre precisão e recall.

## Dados e preparação

O notebook lê a base direto deste link, por isso o CSV não está no repositório:
<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>

- Criação de `Amount_log` e `Amount_Scaled` a partir do valor da transação.
- Separação em 70% para treino e 30% para teste, estratificada (`random_state=42`).
- Remoção de 1.081 linhas duplicadas (19 delas de fraude) antes de uma nova separação.
- Undersampling e SMOTE foram experimentados como código, mas **os dados balanceados não foram usados no treino dos modelos**.

## Comparação entre os modelos

Primeira avaliação, com as duplicatas e limiar 0,5 (classe de fraude):

| Modelo | Precisão | Recall | F1 |
|---|---|---|---|
| Regressão logística (sem escala) | 0,86 | 0,66 | 0,74 |
| Random Forest (`class_weight="balanced"`) | 0,74 | 0,80 | 0,77 |
| XGBoost (`scale_pos_weight=10`) | 0,88 | 0,77 | 0,82 |

A regressão logística desta tabela não convergiu, o que prejudica a comparação.

Validação cruzada com 5 divisões no treino sem duplicatas:

| Modelo | Average precision | Desvio |
|---|---|---|
| Regressão logística (com escala) | 0,748 | 0,088 |
| Random Forest | 0,820 | 0,043 |
| XGBoost | 0,826 | 0,053 |

XGBoost e Random Forest ficaram empatados, considerando a variação. Escolhi o XGBoost, que também teve menos alarmes falsos que o Random Forest na primeira avaliação.

## Limiar de decisão

Comparei cinco limiares em uma validação separada do treino:

| Limiar | Recall | Precisão |
|---|---|---|
| 0,5 | 0,807 | 0,905 |
| **0,3** | **0,831** | **0,896** |
| 0,2 | 0,831 | 0,852 |
| 0,1 | 0,843 | 0,833 |
| 0,05 | 0,855 | 0,763 |

Escolhi **0,3**: detectou mais fraudes que 0,5, com pequena perda de precisão.

Resultado do XGBoost no teste sem duplicatas (142 fraudes):

| Limiar | Precisão | Recall | F1 | Fraudes detectadas | Alarmes falsos |
|---|---|---|---|---|---|
| 0,5 | 0,94 | 0,75 | 0,84 | 107 | 7 |
| **0,3** | **0,92** | **0,76** | **0,83** | **108** | **9** |

No teste, o ganho do limiar 0,3 foi pequeno: uma fraude a mais e dois alarmes falsos a mais. Ainda passaram 34 fraudes.

## O que o SHAP mostrou

As variáveis com maior impacto médio foram **V14** e **V4**, bem à frente de V12, V10 e V18. As variáveis `V1` a `V28` são anonimizadas, então não é possível dizer o que representam no mundo real.

Essa análise foi feita com o primeiro XGBoost (antes da remoção das duplicatas) e apenas com as 100 primeiras transações do teste. Ela não representa necessariamente o comportamento nas fraudes.

## O que mudei em relação à Expert

- Removi as linhas duplicadas e treinei o XGBoost novamente.
- Escolhi o limiar em um conjunto de validação.
- Comparei os três modelos por validação cruzada com average precision.
- Removi o parâmetro `use_label_encoder`, que não é mais usado pelo XGBoost.

## Limitações e próximos passos

- `Amount_Scaled` foi calculada antes da separação entre treino e teste, um pequeno vazamento de dados.
- O teste foi consultado mais de uma vez, então o resultado pode estar um pouco otimista.
- O `GridSearchCV` foi avaliado só por recall, e o melhor modelo dele não foi usado no resultado final.
- Próximos passos: comparar undersampling e SMOTE com o peso de classe, ajustar o limiar do Random Forest, ampliar a busca de hiperparâmetros e testar a hora da transação como variável.

## Como executar

```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn xgboost shap jupyter
jupyter notebook Projeto_1.ipynb
```
