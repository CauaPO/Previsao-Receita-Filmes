# Previsão da Receita de Filmes com Deep Learning

### Regressão sobre dados tabulares — Orçamento, Gênero, Elenco e Engajamento Prévio

*Disciplina: Deep Learning*

📓 **Notebook (Google Colab):** [previsao_receita_filmes_deeplearning.ipynb](https://colab.research.google.com/drive/13704Wkjl-FQjux1K1o2wX90It1J6qJUG?usp=sharing)
📄 **Relatório completo (Google Docs):** [Previsão da Receita de Filmes com Deep Learning](https://docs.google.com/document/d/1Z9mLL35IJbriquSkkft7thNaeB1HkpBdDdUwxO9OU-M)

---

## 1. Introdução

A indústria cinematográfica movimenta bilhões de dólares anualmente, e uma das perguntas mais relevantes para estúdios, distribuidoras e investidores é: **quanto um filme vai arrecadar antes mesmo de chegar aos cinemas?** Decisões como tamanho do orçamento, escolha de elenco, estratégia de marketing e data de lançamento dependem, em grande parte, dessa estimativa.

Este trabalho aborda o problema como uma tarefa de **regressão sobre dados tabulares**: a partir de características conhecidas antes ou no momento do lançamento de um filme — orçamento de produção, gênero, composição do elenco e direção, e métricas de engajamento prévio do público — busca-se prever sua receita de bilheteria.

Foi desenvolvida uma aplicação em Python (Google Colab / Jupyter Notebook) que: (i) coleta e prepara os dados; (ii) constrói atributos derivados que capturam sinais de elenco, gênero e engajamento; (iii) treina uma rede neural do tipo *Multilayer Perceptron* (MLP) para regressão; e (iv) compara seu desempenho com um modelo clássico de referência (Regressão Linear), fornecendo uma análise crítica dos resultados.

### Escolha do dataset

Dataset utilizado: **TMDB 5000 Movie Dataset**, disponível publicamente no Kaggle ([`tmdb/tmdb-movie-metadata`](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)), construído a partir da API do The Movie Database (TMDB). Composto por dois arquivos:

- `tmdb_5000_movies.csv`: título, orçamento (`budget`), receita (`revenue`), gêneros, popularidade, duração, idioma, data de lançamento, votos e nota média, empresas produtoras, entre outros;
- `tmdb_5000_credits.csv`: elenco completo e equipe técnica (diretor, roteirista, etc.) de cada filme, em formato estruturado (JSON).

**Justificativa da escolha:** dentre as alternativas pesquisadas (bases derivadas do Box Office Mojo e do The Numbers, que trazem receita de "fim de semana de estreia" mas dependem de *scraping*, têm cobertura irregular e licenciamento mais incerto), o TMDB 5000 foi selecionado por reunir, em um único lugar e de forma já estruturada, exatamente as quatro dimensões pedidas pelo problema — **orçamento, gênero, elenco e um proxy de engajamento prévio** (popularidade e volume de avaliações do público) —, além de ser amplamente documentado, gratuito, reprodutível e de tamanho adequado (~4.800 filmes após limpeza).

**Limitação assumida:** o TMDB não disponibiliza, de forma confiável para milhares de títulos, a receita específica do fim de semana de estreia. Por isso, foi utilizada a **receita total (`revenue`)** como proxy operacional de "receita de estreia/bilheteria", prática padrão em trabalhos acadêmicos que usam esta base para previsão de sucesso de filmes.

## 2. Desenvolvimento / Técnicas Utilizadas

### 2.1 Pré-processamento dos dados

1. **Junção das tabelas**: `tmdb_5000_movies.csv` e `tmdb_5000_credits.csv` unidas pela chave `id` do filme.
2. **Remoção de dados ausentes mascarados**: valores de `budget` e `revenue` iguais a zero não significam "filme gratuito", mas ausência de informação — filmes abaixo de US$ 1.000 em orçamento/receita foram descartados, assim como registros sem `release_date` ou `runtime` válidos.
3. **Parsing de colunas JSON**: as colunas `genres` e `cast` armazenam listas de dicionários em texto (ex.: `[{"id": 28, "name": "Action"}, ...]`). Nomes de gêneros/atores extraídos via `ast.literal_eval`; diretor obtido filtrando a equipe técnica (`crew`) pelo campo `job == "Director"`.

### 2.2 Engenharia de atributos

- **Orçamento e características básicas**: `budget`, `runtime`, `release_year`, `release_month`.
- **Gênero**: número total de gêneros (`num_genres`) e codificação *one-hot* dos 15 gêneros mais frequentes (`genre_Action`, `genre_Drama`, `genre_Comedy`, ...).
- **Elenco**: tamanho do elenco principal considerado (`cast_size`, top 5 créditos).
- **Engajamento prévio (construído para este trabalho)**: receita média histórica do ator principal e do diretor em filmes anteriores (base ordenada cronologicamente, usando apenas histórico disponível até aquele momento, evitando *data leakage*). Estreantes sem histórico recebem a mediana da base. Complementam essa dimensão as métricas nativas do TMDB `popularity`, `vote_count` e `vote_average`, como proxy do "buzz" em torno do filme.
- **Transformação do alvo**: `revenue` é fortemente assimétrica (poucos *blockbusters* concentram a maior parte da receita). Aplicada `log1p` antes do treinamento, revertida (`expm1`) no cálculo das métricas em dólares.

### 2.3 Divisão dos dados e normalização

80% treino / 20% teste (`train_test_split`, `random_state` fixo). Variáveis numéricas padronizadas (`StandardScaler`) com parâmetros ajustados apenas no conjunto de treino.

### 2.4 Modelos utilizados

1. **Regressão Linear** — baseline simples e interpretável.
2. **Rede Neural (Multilayer Perceptron)** — TensorFlow/Keras:
   - Camadas densas 128 → 64 → 32 neurônios, ativação ReLU;
   - `Dropout` (0.3 e 0.2) entre as camadas densas;
   - Camada de saída linear com 1 neurônio (regressão);
   - Otimizador Adam (lr=1e-3), perda MSE sobre a receita em escala logarítmica;
   - `EarlyStopping` (paciência de 15 épocas, restaurando melhores pesos), até 200 épocas, *batch size* 32.

> Código completo no notebook: [`previsao_receita_filmes_deeplearning.ipynb`](https://colab.research.google.com/drive/13704Wkjl-FQjux1K1o2wX90It1J6qJUG?usp=sharing)

## 3. Resultados

### 3.1 Métricas de desempenho

| Modelo | MAE (US$) | RMSE (US$) | R² |
|---|---|---|---|
| Regressão Linear | US$ 145.168.345 | US$ 942.456.699 | -26,100 |
| Rede Neural (MLP) | US$ 100.279.758 | US$ 240.055.628 | -0,758 |

*MAE*: erro médio absoluto em dólares. *RMSE*: penaliza mais fortemente erros grandes. *R²*: proporção da variância explicada pelo modelo (quanto mais próximo de 1, melhor).

### 3.2 Curva de treinamento e diagnóstico

O notebook gera `diagnostico.png`: (i) curva de perda (loss) de treino e validação da rede neural por época; (ii) dispersão *previsto vs. real*, evidenciando maior dificuldade do modelo em prever *blockbusters* de receita muito acima da média.

### 3.3 Importância dos atributos

Como a Regressão Linear é treinada sobre atributos padronizados, o **valor absoluto do coeficiente** de cada variável funciona como leitura interpretável de importância relativa (gráfico `importancia_atributos.png`). Atributos com maior peso, em ordem: **budget** (≈0,68, de longe o mais importante), **vote_count** (≈0,32), **num_genres** (≈0,31), **genre_Family** (≈0,29), **genre_Comedy** (≈0,28), seguidos por genre_Thriller, genre_Romance, vote_average, genre_Horror, genre_Action, popularity, runtime, genre_Adventure, cast_size e genre_Mystery (todos abaixo de 0,2).

Isso confirma que **orçamento** domina claramente a previsão, com **gênero** e **engajamento do público no TMDB** (vote_count, vote_average, popularity) contribuindo de forma secundária. Chama atenção que **`lead_actor_prior_revenue`** e **`director_prior_revenue`** — as features de engajamento prévio construídas para este trabalho — não aparecem entre os 15 atributos mais importantes, sugerindo que a receita histórica média de um único ator/diretor é um proxy fraco de "fama" frente a sinais diretos de popularidade atual do filme.

### 3.4 Análise crítica

- **Comparação Deep Learning vs. baseline**: a Rede Neural superou claramente a Regressão Linear em erro absoluto e quadrático — MAE 29% menor (US$ 100,3M vs. US$ 145,2M) e RMSE mais de 3,9x menor (US$ 240,1M vs. US$ 942,5M). Porém, **ambos os modelos obtiveram R² negativo** (-0,758 e -26,100, respectivamente), ou seja, pioraram frente a um modelo trivial que sempre prevê a receita média do treino. O R² extremamente negativo da Regressão Linear, somado ao RMSE muito mais alto que o MAE, indica a presença de **poucos filmes-outlier** para os quais o modelo linear extrapola valores absurdos: como o alvo é treinado em `log1p` e revertido com `expm1`, um pequeno erro em log-receita vira um erro de dezenas/centenas de milhões de dólares após a exponenciação. A Rede Neural, com Dropout e EarlyStopping, produz previsões mais conservadoras, daí o RMSE bem menor mesmo com R² ainda negativo.
- **R² negativo em ambos os modelos**: mostra que nenhum dos dois supera a simples média do treino como preditor — provavelmente pela combinação de poucos dados (~4.800 filmes), forte assimetria da receita e outliers extremos no teste. Limitação relevante, não escondida aqui: o foco recai sobre a comparação relativa entre os modelos (rede neural consistentemente melhor) mais do que sobre poder preditivo absoluto alto.
- **Qualidade do proxy de receita**: usar receita total em vez de receita de estreia é uma simplificação — filmes com estratégias de distribuição distintas podem ter a mesma receita total e trajetórias de estreia completamente diferentes.
- **Viés da amostra**: o TMDB 5000 é enviesado para produções de grande/médio orçamento majoritariamente em inglês/Hollywood, limitando a generalização para cinema independente ou de outros mercados.
- **Atualidade dos dados**: base coletada até meados da década de 2010, não contempla filmes recentes.
- **Engenharia de atributos de engajamento**: a métrica de "receita histórica média do ator/diretor" é uma aproximação; métricas mais ricas (engajamento em redes sociais, buscas no Google antes do lançamento) poderiam melhorar a previsão em trabalhos futuros.

### 3.5 Conclusão

O objetivo de prever a receita de filmes a partir de orçamento, gênero, elenco e engajamento prévio foi parcialmente atingido: a Rede Neural (MLP) reduziu o erro absoluto em 29% e o erro quadrático em quase 4x em relação à Regressão Linear, confirmando o ganho de Deep Learning sobre um baseline linear simples. Por outro lado, o R² negativo de ambos os modelos revela baixo poder explicativo geral diante da alta variância e assimetria da receita, penalizada fortemente por outliers em métricas como o RMSE. O **orçamento** confirmou-se como atributo mais determinante, seguido por **gênero** e **engajamento do público no TMDB**; as features de engajamento prévio de elenco/direção tiveram contribuição marginal, sugerindo espaço de melhoria.

**Próximos passos:** (i) tratar/limitar outliers (*clipping*, Huber Loss, ou remoção de blockbusters extremos); (ii) substituir a média histórica de receita de ator/diretor por *embeddings* aprendidos pela própria rede; (iii) incorporar atributos textuais (sinopse) e de marketing/mídia, não disponíveis no TMDB 5000.

## 4. Como reproduzir

1. Abra o notebook no Google Colab (link no topo deste README).
2. Faça upload do seu `kaggle.json` (Kaggle → Account → Create New API Token) quando solicitado.
3. Execute as células em ordem — o notebook baixa o dataset, processa os dados, treina os modelos e gera as métricas e os gráficos (`diagnostico.png`, `importancia_atributos.png`).

## 5. Estrutura do repositório

```
.
├── README.md
└── previsao_receita_filmes_deeplearning.ipynb
```
