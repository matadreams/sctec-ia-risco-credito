# Risco de Crédito — Integração de IA com Dados

Projeto avaliativo da unidade **SCTEC Aperfeiçoar — Integração de IA com Dados T2**, desenvolvido para a **Opção A: Risco de Crédito**.

> O vídeo de apresentação foi desconsiderado conforme orientação do projeto. Este repositório concentra a análise, o pipeline reprodutível, o modelo serializado e a API.

## 1. Contexto de negócio

Uma instituição financeira precisa estimar se uma solicitação de empréstimo tende a resultar em inadimplência (`loan_status = 1`). O modelo não substitui a política de crédito: ele funciona como uma camada de triagem para priorizar análise, reduzir aprovações de maior risco e tornar explícito o custo dos erros.

Nesta solução, o Falso Negativo — classificar um inadimplente como seguro — é mais caro que o Falso Positivo — sinalizar um bom pagador para revisão. Para a simulação financeira, foi adotado custo de **50% do valor do empréstimo** para Falso Negativo e **5% do valor do empréstimo** para Falso Positivo. Essas taxas são hipóteses didáticas e devem ser substituídas por dados reais de perda e margem antes de uso produtivo.

## 2. Base e principais descobertas

A base oficial possui 32.581 registros e 12 colunas. Após a remoção de 165 registros duplicados, foram usados 32.416 registros. A classe inadimplente representa aproximadamente 21,8% da base, caracterizando desbalanceamento.

Foram encontrados valores ausentes em `person_emp_length` e `loan_int_rate`. Também foram tratados como ausentes valores fora de domínio claramente inválidos, como idade acima de 100 anos e tempo de emprego acima de 60 anos. A imputação é feita dentro do `ColumnTransformer`, ajustado somente em `X_train`, evitando Data Leakage.

Outliers de renda, valor do empréstimo e comprometimento foram mantidos quando plausíveis, pois podem representar perfis reais e são relevantes para risco. A árvore de decisão é robusta à escala; para a regressão logística, as variáveis numéricas são imputadas e padronizadas.

### Feature criada

```text
comprometimento_renda = (loan_amnt / person_income) * 100
```

A regra está encapsulada em `src/features.py`, com proteção contra renda ausente ou igual a zero. Ela é aplicada antes do treino e também dentro do fluxo da API por meio do mesmo contrato de entrada; o pipeline recebe a coluna já calculada no script de treinamento. Para uma evolução futura, a função pode ser chamada diretamente em uma camada de transformação da API.

## 3. Modelagem e anti-leakage

O split é estratificado com `test_size=0.20` antes do ajuste de imputadores, escalonadores, codificadores ou estimadores. O pré-processamento é encapsulado em `ColumnTransformer`:

- variáveis numéricas: mediana + indicadores de ausência + `StandardScaler`;
- variáveis categóricas: moda + `OneHotEncoder(handle_unknown="ignore")`;
- desbalanceamento: `class_weight="balanced"` nos estimadores;
- modelos: Regressão Logística e Árvore de Decisão.

Foram testados quatro valores de complexidade por família:

- Regressão Logística: `C ∈ {0.01, 0.1, 1.0, 10.0}`;
- Árvore de Decisão: `max_depth ∈ {3, 5, 8, 12}`.

Os resultados completos ficam em `reports/model_comparison.csv`. O campeão foi `DecisionTree_depth=12`, com ROC-AUC de teste de aproximadamente **0,9151**. O melhor modelo alternativo foi a regressão logística com `C=10.0`, com ROC-AUC de aproximadamente **0,8786**.

A árvore de profundidade 12 apresenta diferença entre treino e teste, mas ainda generaliza melhor que as demais configurações. A profundidade 8 é uma alternativa mais conservadora: apresenta F1 de teste ligeiramente superior no corte 0,50 e menor complexidade. A escolha da profundidade 12 neste projeto prioriza ranking de risco e recall após a calibração financeira.

## 4. Threshold e veredito

O corte padrão de 0,50 não é tratado como regra de negócio. Foram avaliados thresholds de 0,20 a 0,70. Com as hipóteses de custo adotadas, o threshold de menor custo foi **0,25**, aumentando a sensibilidade para inadimplentes:

- recall da classe inadimplente no threshold 0,25: aproximadamente **0,8914**;
- matriz de confusão no teste: `[[3496, 1570], [154, 1264]]`;
- modelo salvo: árvore de decisão com `max_depth=12`;
- artefato: `models/credit_risk_pipeline.joblib`.

O modelo deve ser usado como triagem. Uma classificação positiva retorna risco alto e recomendação de análise manual, não uma recusa automática definitiva.

## 5. Estrutura

```text
├── app/
│   ├── main.py
│   └── schemas.py
├── data/raw/credit_risk.csv
├── models/credit_risk_pipeline.joblib
├── notebooks/01_credit_risk_analysis.ipynb
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   ├── model_results.json
│   └── threshold_analysis.csv
├── src/
│   ├── features.py
│   ├── modeling.py
│   └── train.py
├── requirements.txt
└── README.md
```

## 6. Como executar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
```

O treinamento gera o artefato `.joblib`, os relatórios tabulares e os gráficos em `reports/figures/`.

Para subir a API:

```bash
uvicorn app.main:app --reload
```

Acesse `http://127.0.0.1:8000/docs` para usar o Swagger UI.

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Exemplo de predição

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "person_age": 28,
    "person_income": 55000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4,
    "loan_intent": "EDUCATION",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.18,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 5
  }'
```

A resposta contém `probability_default`, `classification`, `risk_level`, `recommended_action` e `threshold_used`.

## 7. Dicionário de dados resumido

| Campo | Descrição |
|---|---|
| `person_age` | Idade do solicitante |
| `person_income` | Renda anual |
| `person_home_ownership` | Tipo de moradia |
| `person_emp_length` | Tempo de emprego em anos |
| `loan_intent` | Finalidade do empréstimo |
| `loan_grade` | Grau de risco do empréstimo |
| `loan_amnt` | Valor solicitado |
| `loan_int_rate` | Taxa de juros |
| `loan_status` | Alvo: 1 inadimplente, 0 adimplente |
| `loan_percent_income` | Parcela da renda comprometida, conforme a base |
| `cb_person_default_on_file` | Histórico de inadimplência |
| `cb_person_cred_hist_length` | Extensão do histórico de crédito |
| `comprometimento_renda` | Feature criada: valor do empréstimo dividido pela renda, em percentual |

## 8. Boas práticas de versionamento sugeridas

```bash
git checkout -b feat/eda-limpeza
git add . && git commit -m "feat: adiciona análise exploratória e limpeza"
git checkout -b feat/pipeline-modelagem
git commit -am "feat: implementa pipeline e calibração financeira"
git checkout -b feat/api-fastapi
git commit -am "feat: adiciona API de risco com FastAPI"
```
