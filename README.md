# Cinevetor

Motor de recomendação de filmes por similaridade de conteúdo, desenvolvido como
projeto de estudo de SQL, Python, embeddings e bancos de dados vetoriais.

Escolha um filme e explore cinco sugestões com histórias semelhantes, suas
sinopses e um mapa interativo do catálogo. A busca considera **sinopse, gêneros e
palavras-chave**. Notas e popularidade aparecem como contexto e não ordenam as
recomendações.

## Demonstração online

**[Abrir o Cinevetor](https://yudji20.github.io/cinevetor/)**

Hospedado no GitHub Pages. A página contém o catálogo e as recomendações
pré-calculadas; pesquisa, cartões e mapa funcionam diretamente no navegador.

## O que o projeto faz

- Organiza o catálogo da TMDB em SQLite e seleciona filmes com sinopse usando SQL.
- Gera embeddings de 384 dimensões com o encoder pré-treinado all-MiniLM-L6-v2.
- Persiste os vetores no Chroma e recupera vizinhos com similaridade de cosseno.
- Exclui o filme consultado e devolve cinco recomendações distintas.
- Exporta uma interface HTML interativa que funciona localmente, sem servidor.
- Verifica a busca aproximada comparando uma amostra com a busca exata.

## Executar no Windows

Testado com Python 3.13. Execute os comandos na pasta clonada do projeto:

```powershell
git clone https://github.com/Yudji20/cinevetor.git
cd cinevetor
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe baixar_base.py
.venv/Scripts/python.exe preparar_modelo.py
.venv/Scripts/python.exe motor.py
.venv/Scripts/python.exe montar_site.py
```

Abra **`output/cinevetor.html`** no navegador. Pesquise pelo título original de um
filme ou clique em uma sugestão para continuar a exploração.

No Linux/macOS, use `.venv/bin/python` no lugar de `.venv/Scripts/python.exe`.
Os downloads iniciais precisam de internet. A geração dos embeddings pode levar
alguns minutos na CPU; eles ficam em cache para as próximas execuções.

Se o download automático do Kaggle não estiver disponível, baixe o ZIP na
[página da base](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) e
salve-o como `data/tmdb.zip`, contendo `tmdb_5000_movies.csv`.

Para consultar diretamente o banco vetorial, usando o ID TMDB de Interstellar:

```powershell
.venv/Scripts/python.exe motor.py --filme 157336
```

## Como funciona

```mermaid
flowchart LR
    A[CSV TMDB] --> B[Catálogo em SQLite]
    B --> C[Sinopse, gêneros e palavras-chave]
    C --> D[MiniLM: vetor de 384 dimensões]
    D --> E[Chroma: busca por cosseno]
    E --> F[Cinco filmes semelhantes]
    F --> G[Interface HTML]
```

1. O CSV é carregado em `data/catalogo.sqlite`. A consulta em `catalogo.sql`
   seleciona filmes com sinopse preenchida; os IDs distinguem títulos repetidos.
2. Sinopse, gêneros e palavras-chave são concatenados em um texto por filme.
   Título, avaliações, popularidade, receita e orçamento não entram no embedding.
3. O modelo gera uma representação por token. Calculamos a média com máscara
   para ignorar padding e normalizamos o vetor resultante com norma L2.
4. O Chroma grava os vetores em `data/chroma/` e usa distância de cosseno com
   índice HNSW. Similaridade é calculada como `1 - distância`.
5. O motor pré-calcula cinco vizinhos por filme e os inclui no HTML. A interface
   consulta esses resultados prontos; o modelo e o banco não executam no navegador.

O modelo é usado com seus pesos pré-treinados, sem ajuste fino. Sua revisão fica
registrada em `data/model/source.json`. O cache só é reutilizado quando texto,
catálogo, configuração e revisão do modelo coincidem.

## Resultados da execução inicial

| Verificação | Resultado |
|---|---:|
| Filmes no CSV | 4.803 |
| Filmes com sinopse indexados | 4.799 |
| Registros excluídos por falta de sinopse | 4 |
| Dimensões por vetor | 384 |
| Recomendações distintas por filme | 5 |
| Consultas comparadas com a busca exata | 50 |
| Recall@5 da recuperação nessa amostra | 1,0 |

`output/validacao.json` registra as verificações. Recall aqui mede a recuperação
dos vizinhos vetoriais e não a satisfação de usuários ou a relevância semântica.

Exemplo: as primeiras sugestões para **Interstellar** na execução inicial foram
Prometheus (0,690), Mission to Mars (0,619) e The Inhabited Island (0,596).
Resultados podem mudar conforme a versão dos dados, do modelo e das bibliotecas.

## Estrutura

```text
baixar_base.py        Download do ZIP público da TMDB
preparar_modelo.py    Download do encoder e registro da revisão
catalogo.sql         Seleção do catálogo usando SQL
motor.py             Embeddings, indexação, recomendações e validação
interface.html       Template da demonstração
montar_site.py        Geração do site estático para GitHub Pages
requirements.txt     Dependências do projeto
docs/index.html      Site público com as recomendações pré-calculadas
data/                Dados, modelo, cache e bancos locais (ignorado pelo Git)
output/              HTML e resultados gerados (ignorado pelo Git)
```

## Atualizar o site

Depois de alterar o template ou gerar novas recomendações, execute
`python montar_site.py` e envie `docs/index.html` e `docs/.nojekyll` ao GitHub.
O GitHub Pages publica a pasta `/docs` da branch `codex/cinevetor`.
Somente o catálogo usado na demonstração e os resultados derivados estão no
site; os bancos, os vetores completos e os pesos do modelo permanecem locais.

## Limitações

- O catálogo é um recorte histórico da TMDB.
- O modelo é voltado a textos em inglês; cada entrada é limitada a 256 tokens.
- A similaridade descreve proximidade de conteúdo, não probabilidade de gostar.
- O mapa usa PCA em duas dimensões e perde informação. A busca usa os vetores
  completos de 384 dimensões.
- Gêneros e termos em comum nos cartões são comparações de metadados, não
  explicações causais do encoder.
- A qualidade das sugestões ainda precisa de avaliação humana.

## Fontes e atribuição

- Dados: [TMDB 5000 Movie Dataset no Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata),
  com informações provenientes de [The Movie Database](https://www.themoviedb.org/).
- Modelo: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
- Banco vetorial: [Chroma](https://docs.trychroma.com/docs/collections/configure).

Este repositório contém código, instruções e a demonstração estática. O ZIP
original, os pesos do modelo e os bancos são baixados ou produzidos localmente.
Consulte as condições de uso das fontes para reutilizar ou redistribuir esses materiais.
