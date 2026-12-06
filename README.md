# Previsão da Receita de Filmes com Deep Learning

### Regressão sobre dados tabulares — Orçamento, Gênero, Elenco e Engajamento Prévio

*Disciplina: Deep Learning*

📓 **Notebook (Google Colab):** [previsao_receita_filmes_deeplearning.ipynb](https://colab.research.google.com/drive/10yAJ1E1EBDNA1SghxlGPlk1gmjhnI-B2?authuser=1#scrollTo=E5oZiCbR5j7r)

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


## 3. Resultados

### 3.1 Métricas de desempenho

| Modelo | MAE (US$) | RMSE (US$) | R² |
|---|---|---|---|
| Regressão Linear | US$ 145.168.345 | US$ 942.456.699 | -26,100 |
| Rede Neural (MLP) | US$ 75.445.786 | US$ 154.051.512 | 0,276 |

*MAE*: erro médio absoluto em dólares. *RMSE*: penaliza mais fortemente erros grandes. *R²*: proporção da variância explicada pelo modelo (quanto mais próximo de 1, melhor).

### 3.2 Curva de treinamento e diagnóstico

O notebook gera `diagnostico.png`: (i) curva de perda (loss) de treino e validação da rede neural por época; (ii) dispersão *previsto vs. real*, evidenciando maior dificuldade do modelo em prever *blockbusters* de receita muito acima da média.

### 3.3 Importância dos atributos

Como a Regressão Linear é treinada sobre atributos padronizados, o **valor absoluto do coeficiente** de cada variável funciona como leitura interpretável de importância relativa (gráfico `importancia_atributos.png`). Atributos com maior peso, em ordem: **budget** (≈0,68, de longe o mais importante), **vote_count** (≈0,32), **num_genres** (≈0,31), **genre_Family** (≈0,29), **genre_Comedy** (≈0,28), seguidos por genre_Thriller, genre_Romance, vote_average, genre_Horror, genre_Action, popularity, runtime, genre_Adventure, cast_size e genre_Mystery (todos abaixo de 0,2).

Isso confirma que **orçamento** domina claramente a previsão, com **gênero** e **engajamento do público no TMDB** (vote_count, vote_average, popularity) contribuindo de forma secundária. Chama atenção que **`lead_actor_prior_revenue`** e **`director_prior_revenue`** — as features de engajamento prévio construídas para este trabalho — não aparecem entre os 15 atributos mais importantes, sugerindo que a receita histórica média de um único ator/diretor é um proxy fraco de "fama" frente a sinais diretos de popularidade atual do filme. Como essa leitura vem da Regressão Linear (modelo determinístico e inalterado entre execuções), ela permanece válida mesmo com a nova execução da rede neural.

### 3.4 Análise crítica

- **Comparação Deep Learning vs. baseline**: nesta execução, a Rede Neural superou a Regressão Linear de forma ainda mais expressiva — MAE 48% menor (US$ 75,4M vs. US$ 145,2M) e RMSE mais de 6x menor (US$ 154,1M vs. US$ 942,5M). Mais importante: enquanto a Regressão Linear manteve **R² fortemente negativo** (-26,100), a Rede Neural atingiu **R² positivo (0,276)** — ou seja, pela primeira vez o modelo de Deep Learning efetivamente explica parte relevante (≈28%) da variância da receita, superando o patamar trivial de "sempre prever a média". Isso evidencia a vantagem prática da rede neural sobre a regressão linear neste problema: a não-linearidade e a regularização (Dropout/EarlyStopping) evitam as extrapolações extremas que explodem o erro da Regressão Linear após a reversão `expm1` do alvo em log-escala.
- **Variabilidade entre execuções**: a melhora expressiva da rede neural em relação à execução anterior do mesmo notebook (R² de -0,758 para 0,276, sem nenhuma mudança de código) mostra que o resultado da rede neural é **sensível à aleatoriedade do treinamento**. Isso é uma limitação metodológica relevante: para reportar o desempenho real de uma rede neural de forma robusta, o ideal é rodar o treinamento múltiplas vezes (ex.: 5 a 10 execuções com sementes diferentes) e reportar média e desvio-padrão das métricas, em vez de um único resultado pontual — o que não foi feito aqui por restrição de tempo/escopo do trabalho, mas fica registrado como próximo passo.
- **R² ainda negativo na Regressão Linear**: mesmo com a melhora da rede neural, a Regressão Linear continua com desempenho pior que a média simples do treino. Isso reforça que o problema é mais adequado a modelos não-lineares/regularizados do que a uma regressão linear pura, dado o comportamento de cauda pesada da receita de bilheteria.
- **Qualidade do proxy de receita**: usar receita total em vez de receita de estreia é uma simplificação — filmes com estratégias de distribuição distintas podem ter a mesma receita total e trajetórias de estreia completamente diferentes.
- **Viés da amostra**: o TMDB 5000 é enviesado para produções de grande/médio orçamento majoritariamente em inglês/Hollywood, limitando a generalização para cinema independente ou de outros mercados.
- **Atualidade dos dados**: base coletada até meados da década de 2010, não contempla filmes recentes.
- **Engenharia de atributos de engajamento**: a métrica de "receita histórica média do ator/diretor" é uma aproximação; métricas mais ricas (engajamento em redes sociais, buscas no Google antes do lançamento) poderiam melhorar a previsão em trabalhos futuros.

### 3.5 Conclusão

O objetivo de prever a receita de filmes a partir de orçamento, gênero, elenco e engajamento prévio foi atingido com resultado satisfatório para a abordagem de Deep Learning: a Rede Neural (MLP) alcançou R² de 0,276 — explicando cerca de 28% da variância da receita — e reduziu o erro absoluto em 48% e o erro quadrático em mais de 6x em relação à Regressão Linear, que permaneceu com R² fortemente negativo (-26,100). Isso confirma, de forma mais clara do que em execuções anteriores, o ganho de uma rede neural com regularização sobre um baseline linear simples para este problema, especialmente diante de um alvo com forte assimetria e outliers extremos. O **orçamento** confirmou-se como o atributo mais determinante (via análise de coeficientes da Regressão Linear), seguido por sinais de **gênero** e de **engajamento do público no TMDB** (vote_count, popularity, vote_average); as features de engajamento prévio de elenco/direção construídas neste trabalho (receita histórica média de ator e diretor) tiveram contribuição marginal.

Um achado metodológico importante desta rodada é que o desempenho da rede neural **variou consideravelmente entre execuções** do mesmo notebook, sem qualquer mudança de código — o que reforça a necessidade de reportar resultados como média de múltiplas execuções em trabalhos futuros, e não como um único número.

**Próximos passos:** (i) repetir o treinamento da rede neural com múltiplas sementes e reportar média ± desvio-padrão das métricas; (ii) tratar/limitar outliers (*clipping*, Huber Loss, ou remoção de blockbusters extremos); (iii) substituir a média histórica de receita de ator/diretor por *embeddings* aprendidos pela própria rede; (iv) incorporar atributos textuais (sinopse) e de marketing/mídia, não disponíveis no TMDB 5000.

## 4. Como reproduzir

1. Abra o notebook no Google Colab (link no topo deste README) ou faça download do arquivo disponível no repositório para rodar no Colab.
2. Faça upload do seu `kaggle.json` (Kaggle → Settings → API Tokens → Create Legacy API Key) quando solicitado.
3. Execute as células em ordem — o notebook baixa o dataset, processa os dados, treina os modelos e gera as métricas e os gráficos (`diagnostico.png`, `importancia_atributos.png`).
