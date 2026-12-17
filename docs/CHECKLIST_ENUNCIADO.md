# Checklist do enunciado (Tema 1: Embeddings, Transformers e Fine-Tuning)

## Objetivo
Investigar representações vetoriais de modelos pré-treinados em problemas de classificação, regressão ou reconhecimento de padrões.
→ Classificação de redações do ENEM em 3 faixas de nota.

## Requisitos experimentais

| Requisito | Situação | Onde |
|---|---|---|
| Base pública de texto, imagem, áudio, sinais ou sequências biológicas | Atendido: Essay-BR (texto, 6.577 redações) | Notebook §2; relatório §3.2 |
| Pelo menos um modelo pré-treinado para extrair embeddings | Atendido: MiniLM multilíngue e BERTimbau | Notebook §3; relatório §3.5 |
| Pelo menos duas estratégias de representação | Atendido: TF-IDF, MiniLM e BERTimbau | Notebook §3 |
| Pelo menos dois modelos preditivos | Atendido: Regressão Logística e SVM linear | Notebook §4 |
| Estratégia de adaptação (fine-tuning, feature extraction ou LoRA) | Atendido: *feature extraction* (modelos congelados) | Relatório §2.4 e §3.1 |
| Avaliação quantitativa | Atendido: acurácia, F1 macro, QWK, validação cruzada de 5 partes, baseline e custo de extração | Notebook §4 e §5; relatório §4 |
| SHAP ou LIME, quando aplicável | Atendido: LIME + coeficientes da Regressão Logística + PCA | Notebook §6; relatório §4.6 |
| Fluxo Dados → Encoder → Embeddings → Predição → Avaliação | Atendido | Relatório, Figura 1 |

## Entrega (um único PDF no SIGAA)

| Item | Situação |
|---|---|
| Identificação dos integrantes e contribuições | Nome preenchido; **falta a matrícula** |
| Relatório técnico, no máximo 20 páginas | Atendido (13 páginas) |
| Link do vídeo da apresentação (4 a 5 min) | **Pendente**: gravar e colocar o link |
| Link do repositório com código e instruções de execução | **Pendente**: publicar este repositório e colocar o link |
| Links das bases de dados e demais materiais | Atendido (Essay-BR e modelos do Hugging Face) |
| Verificar links e permissões antes de enviar | **Fazer**: repositório público e vídeo com acesso aberto |

## Critérios de avaliação (10 pontos)

| Critério | Pontos |
|---|---|
| Definição do problema e objetivos | 1,00 |
| Fundamentação teórica | 1,00 |
| Arquitetura e metodologia | 1,50 |
| Implementação computacional | 2,00 |
| Experimentos e resultados | 2,00 |
| Análise crítica e discussão | 1,00 |
| Qualidade do relatório | 0,75 |
| Apresentação e participação do grupo | 0,75 |
