# Correção automática de redações do ENEM: TF-IDF × embeddings de Transformers

Projeto da **3ª unidade** de **Inteligência Artificial** (DCA / UFRN, prof. Marcelo A. C. Fernandes).
**Tema 1: Embeddings, Transformers e Fine-Tuning.**

**Autora:** Larissa Soares de Souza

**Problema:** dado o texto de uma redação no formato do ENEM, prever a faixa de nota (**Baixa**, **Média** ou **Alta**).

```
Dados → Encoder → Embeddings → Predição → Avaliação
Essay-BR → (TF-IDF | MiniLM | BERTimbau) → vetores → (Reg. Logística | SVM linear) → F1 macro, QWK, acurácia
```

## Links

| Item | Link |
|---|---|
| Vídeo da apresentação (4 a 5 min) | **PREENCHER** |
| Relatório (PDF) | **PREENCHER** (enviado pelo SIGAA) |
| Base de dados (Essay-BR, licença MIT) | https://github.com/lplnufpi/essay-br |
| BERTimbau | https://huggingface.co/neuralmind/bert-base-portuguese-cased |
| MiniLM multilíngue | https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |

## Resultados principais (conjunto de teste, 1.313 redações)

| Representação | Modelo | F1 macro (CV treino) | Acurácia | F1 macro | QWK |
|---|---|---|---|---|---|
| TF-IDF | Regressão Logística | 0,627 ± 0,023 | 0,615 | 0,617 | 0,598 |
| TF-IDF | SVM linear | 0,617 ± 0,018 | 0,621 | 0,620 | 0,593 |
| MiniLM | Regressão Logística | 0,541 ± 0,017 | 0,548 | 0,551 | 0,467 |
| MiniLM | SVM linear | 0,537 ± 0,016 | 0,545 | 0,545 | 0,463 |
| BERTimbau | Regressão Logística | 0,620 ± 0,019 | 0,620 | **0,623** | **0,622** |
| BERTimbau | SVM linear | 0,600 ± 0,024 | 0,597 | 0,598 | 0,581 |
| Baseline (classe mais comum) | | | 0,361 | 0,177 | 0,000 |

Custo para gerar a representação (Colab com GPU): TF-IDF 3,7 s · MiniLM 72,9 s · BERTimbau 166,6 s.

**Leitura:** o BERTimbau + Regressão Logística teve o maior F1 macro e QWK no teste, mas ficou praticamente empatado com o TF-IDF
(diferença menor que o desvio-padrão da validação cruzada), que é cerca de 45× mais rápido. O MiniLM teve o pior desempenho.
Detalhes, limitações e interpretabilidade (PCA, coeficientes, LIME) estão no relatório.

## Estrutura do repositório

```
notebooks/Projeto_IA_Unidade3_EssayBR.ipynb   notebook completo (Colab), gera tudo em resultados/
scripts/reproduzir_tfidf.py                   reprodução das linhas TF-IDF sem GPU (~3 min)
resultados/                                   tabelas (.csv) e figuras (.png) geradas pelo notebook
relatorio/                                    fonte LaTeX do relatório (main.tex) e figuras
docs/CHECKLIST_ENUNCIADO.md                   requisitos do enunciado × onde cada um foi atendido
docs/roteiro_video.md                         roteiro para o vídeo de 4 a 5 minutos
requirements.txt                              dependências
```

## Como executar

### Opção 1: Google Colab (recomendada, usa GPU)

1. Abra o notebook no Colab: `notebooks/Projeto_IA_Unidade3_EssayBR.ipynb`
   (ou use o link `https://colab.research.google.com/github/SEU_USUARIO/NOME_DO_REPO/blob/main/notebooks/Projeto_IA_Unidade3_EssayBR.ipynb`).
2. *Ambiente de execução → Alterar o tipo de ambiente de execução → T4 GPU*.
3. *Ambiente de execução → Executar tudo*. O notebook instala as dependências, baixa a base Essay-BR, gera os embeddings,
   treina os modelos e salva tabelas e figuras na pasta `resultados/` (e um `resultados.zip` na última célula).

Sem GPU, o notebook pula o BERTimbau automaticamente (`USAR_BERTIMBAU`).

### Opção 2: máquina local

```bash
git clone https://github.com/SEU_USUARIO/NOME_DO_REPO.git
cd NOME_DO_REPO
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Projeto_IA_Unidade3_EssayBR.ipynb
```

As células com `!pip` e `!git clone` funcionam no Colab e no Jupyter. Para reproduzir só o TF-IDF, sem GPU:

```bash
python scripts/reproduzir_tfidf.py
```

Os valores esperados são os da tabela acima (linhas TF-IDF: F1 macro 0,617 e 0,620).

### Reprodutibilidade

Semente 42 em todas as divisões e validações. Os tempos de extração dependem do hardware, e os embeddings podem variar
levemente entre versões de bibliotecas e GPUs.

## Compilar o relatório

Envie a pasta `relatorio/` para o Overleaf (ou rode `pdflatex main.tex` duas vezes). Os campos amarelos `[PREENCHER: ...]` devem ser
completados antes da entrega.

## Declaração de uso de IA

Uma ferramenta de IA generativa (Claude, da Anthropic) foi usada para auxiliar na estruturação do código, na explicação de conceitos e
na redação de rascunhos do relatório. O código foi executado pela autora no Google Colab, e os resultados apresentados são os gerados
nessa execução.

## Licença

Código sob licença MIT (arquivo `LICENSE`). A base Essay-BR tem licença própria (MIT), disponível no repositório original.
