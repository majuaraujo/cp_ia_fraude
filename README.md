# Detecção de Fraudes em Cartão de Crédito — Comparação entre Isolation Forest e Regressão Logística

> Trabalho da disciplina de Inteligência Artificial — FIAP
> CP4 (Checkpoint 4)

## Integrantes

| RM      | Nome                |
|---------|---------------------|
| 553377  | Enzo Rodrigues      |
| 553266  | Hugo Santos         |
| 553384  | Maria Júlia         |
| 553521  | Rafael Cristofali   |

## Objetivo

Comparar o desempenho de uma abordagem supervisionada (Regressão Logística) e de uma abordagem não supervisionada (Isolation Forest) na tarefa de detecção de fraudes em transações de cartão de crédito, em um cenário de classes severamente desbalanceadas. Avaliar também o impacto da aplicação de PCA adicional sobre as features já transformadas, comparando métricas como precisão, recall, F1-score, AUC-ROC e matriz de confusão.

## Dataset

Utiliza-se o conjunto de dados **Credit Card Fraud Detection**, disponibilizado pelo grupo de pesquisa MLG-ULB no Kaggle:

- Link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Total de transações: 284.807
- Fraudes: 492 (~0,17% do total — forte desbalanceamento de classes)
- Atributos: `Time`, `Amount`, `Class` (rótulo: 0 = legítima, 1 = fraude) e `V1..V28`, que são componentes principais obtidos por PCA pelos próprios autores do dataset, por questão de confidencialidade dos dados originais dos titulares de cartão.

## Como executar

### 1. Pré-requisitos

- Python 3.10 ou superior (o projeto foi testado com Python 3.13.7).
- `pip` atualizado.

### 2. Setup do ambiente

```bash
# Clonar/entrar no diretório do projeto
cd cp4-alt

# Criar ambiente virtual
python -m venv .venv

# Ativar ambiente virtual
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# Instalar dependências
pip install -r requirements.txt
```

### 3. Baixar o dataset

O arquivo `creditcard.csv` (~150 MB) **não é versionado** neste repositório. Baixe-o manualmente:

1. Acesse https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (login no Kaggle é obrigatório).
2. Clique em **Download** para obter o `archive.zip`.
3. Extraia o conteúdo e copie o arquivo `creditcard.csv` para a **raiz** deste projeto, ao lado de `main.ipynb`.

### 4. Rodar o notebook

```bash
jupyter notebook main.ipynb
```

Execute as células em ordem, a partir do topo.

## Estrutura

```
cp4-alt/
├── .gitignore
├── README.md
├── requirements.txt
├── atividade_fraude.pdf      # Enunciado oficial da atividade
├── creditcard.csv            # Dataset (baixar manualmente do Kaggle)
└── main.ipynb                # Notebook principal com toda a análise
```

## Estrutura do trabalho

O notebook `main.ipynb` está organizado em seis partes principais, em conformidade com o enunciado descrito em `atividade_fraude.pdf`:

1. **Carregamento e exploração inicial** — leitura do CSV, inspeção de tipos, valores ausentes e estatísticas descritivas.
2. **Análise exploratória (EDA)** — distribuição da variável `Class`, distribuições de `Time` e `Amount`, correlações.
3. **Pré-processamento** — escalonamento de `Time` e `Amount` com `StandardScaler` e particionamento estratificado em treino/teste.
4. **Modelagem supervisionada** — treinamento de Regressão Logística com tratamento do desbalanceamento via `class_weight="balanced"`.
5. **Modelagem não supervisionada** — treinamento de Isolation Forest com `contamination` ajustado à proporção de fraudes do conjunto de treino.
6. **Avaliação e comparação** — relatórios de classificação, matrizes de confusão, curvas ROC e Precision-Recall, e discussão final, incluindo experimento com PCA adicional sobre as features já transformadas.

## Principais conclusões

- A Regressão Logística com `class_weight="balanced"` apresentou melhor F1-score e maior precisão na classe minoritária do que o Isolation Forest, beneficiando-se diretamente dos rótulos disponíveis.
- O Isolation Forest mantém-se competitivo em recall sem precisar de rótulos no treino, sendo uma alternativa relevante em cenários onde rotular fraudes é caro ou inviável.
- A aplicação de PCA adicional sobre as features `V1..V28` teve efeito neutro a levemente negativo, comportamento esperado, já que essas variáveis **já são** componentes principais — uma nova projeção tende a apenas reordenar a variância sem agregar informação.
- A métrica de acurácia é enganosa neste problema: dado o desbalanceamento de ~0,17%, prever sempre "não fraude" já produziria acurácia superior a 99,8%. Por isso, F1-score, recall na classe positiva e AUC da curva Precision-Recall foram priorizados na comparação.
- Modelos supervisionados oferecem maior interpretabilidade dos coeficientes; o Isolation Forest, por outro lado, é mais robusto a desvios na distribuição de fraudes, mas menos transparente sobre os fatores que motivam a anomalia.

## Tecnologias

- Python 3.13
- scikit-learn (LogisticRegression, IsolationForest, PCA, StandardScaler, métricas)
- pandas
- numpy
- matplotlib
- seaborn
- Jupyter Notebook
