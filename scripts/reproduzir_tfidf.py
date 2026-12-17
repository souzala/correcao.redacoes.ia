"""Reprodução rápida (sem GPU) das linhas TF-IDF da tabela de resultados.

Refaz a limpeza, a criação das 3 classes, a divisão 80/20 (semente 42) e o
GridSearchCV (5 partes) para TF-IDF + Regressão Logística / SVM linear.
Os embeddings (MiniLM e BERTimbau) exigem GPU e estão no notebook.

Uso:  python scripts/reproduzir_tfidf.py
"""
import ast, os, subprocess
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score

SEED = 42
CLASSES = ['Baixa', 'Média', 'Alta']

if not os.path.exists('essay-br'):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/lplnufpi/essay-br.git'], check=True)

df = pd.read_csv('essay-br/extended-corpus/extended_essay-br.csv')
df['texto'] = df['essay'].apply(lambda s: ' '.join(ast.literal_eval(s)))
df['texto'] = df['texto'].str.replace(r'\s+', ' ', regex=True).str.strip()
df['n_palavras'] = df['texto'].str.split().str.len()
n0 = len(df)
df = df[df['n_palavras'] >= 50].drop_duplicates('texto').reset_index(drop=True)
df['faixa'] = pd.cut(df['score'], bins=[-1, 560, 720, 1000], labels=CLASSES).astype(str)
print(f'Redações: {n0} -> {len(df)} após limpeza | classes:', df['faixa'].value_counts().reindex(CLASSES).to_dict())

textos, y = df['texto'].values, df['faixa'].values
idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED)
print('Treino:', len(idx_tr), '| Teste:', len(idx_te))

ordem = {c: i for i, c in enumerate(CLASSES)}
para_int = lambda v: np.array([ordem[x] for x in v])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
modelos = {
    'Regressão Logística': lambda: LogisticRegression(max_iter=3000),
    'SVM linear': lambda: LinearSVC(dual='auto', max_iter=10000),
}
for nome, fabrica in modelos.items():
    pipe = Pipeline([
        ('rep', TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=100000)),
        ('clf', fabrica()),
    ])
    gs = GridSearchCV(pipe, {'clf__C': [0.01, 0.1, 1, 10]}, cv=cv, scoring='f1_macro', n_jobs=-1)
    gs.fit(textos[idx_tr], y[idx_tr])
    pred = gs.predict(textos[idx_te]); i = gs.best_index_
    print(f"TF-IDF + {nome}: C={gs.best_params_['clf__C']} | dim={len(gs.best_estimator_['rep'].vocabulary_)} | "
          f"CV F1={gs.cv_results_['mean_test_score'][i]:.3f}±{gs.cv_results_['std_test_score'][i]:.3f} | "
          f"acc={accuracy_score(y[idx_te], pred):.3f} | F1 macro={f1_score(y[idx_te], pred, average='macro'):.3f} | "
          f"QWK={cohen_kappa_score(para_int(y[idx_te]), para_int(pred), weights='quadratic'):.3f}")
