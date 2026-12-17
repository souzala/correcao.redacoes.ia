# Roteiro do vídeo (4 a 5 minutos)

Dica: mostre o relatório ou o notebook na tela enquanto fala, e fale com as suas palavras.

| Tempo | Conteúdo | Mostrar |
|---|---|---|
| 0:00 a 0:30 | Problema e objetivo: prever a faixa de nota (Baixa, Média, Alta) de redações do ENEM e comparar formas de representar o texto | Capa do relatório |
| 0:30 a 1:15 | Dados: Essay-BR, 6.577 redações, 6.564 após a limpeza; como as 3 classes foram criadas | Figura 2 (distribuição das notas) |
| 1:15 a 2:15 | Método: pipeline Dados → Encoder → Embeddings → Predição → Avaliação; TF-IDF, MiniLM e BERTimbau; *feature extraction*; Regressão Logística e SVM; validação cruzada para escolher `C` | Figura 1 (pipeline) |
| 2:15 a 3:30 | Resultados: tabela, empate entre BERTimbau e TF-IDF, custo de tempo (45×), MiniLM pior, matriz de confusão | Tabela de resultados e matriz de confusão |
| 3:30 a 4:15 | Interpretação e limitações: PCA, palavras por classe, LIME; tema versus qualidade; sem fine-tuning; sem teste estatístico | Figuras do PCA e do LIME |
| 4:15 a 4:45 | Conclusão e trabalhos futuros: fine-tuning do BERTimbau, separar treino e teste por tema, regressão da nota | Seção de conclusões |

Antes de enviar: deixe o vídeo com **acesso aberto por link** e confira em uma janela anônima.
