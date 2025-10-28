import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, f1_score
import matplotlib.pyplot as plt
import re
import os
from itertools import product

def ler_fasta(caminho_arquivo, limite=100):
    sequencias, classes = [], []
    with open(caminho_arquivo, "r") as f:
        seq = ""
        for linha in f:
            if len(sequencias) >= limite:
                break
            linha = linha.strip()
            if linha.startswith(">"):
                if seq:
                    sequencias.append(seq)
                    seq = ""
                classe = re.search(r' ([a-z]\.\d+\.\d+\.\d+)', linha)
                classes.append(classe.group(1) if classe else "desconhecida")
            else:
                seq += linha
        if seq and len(sequencias) < limite:
            sequencias.append(seq)

    unicos = list(dict.fromkeys(sequencias))
    return unicos, classes[:len(unicos)]

#------

def gerar_kmers(sequencias, k=3):
    aminoacidos = list("ACDEFGHIKLMNPQRSTVWY")
    combs = [''.join(p) for p in product(aminoacidos, repeat=k)]
    comb_index = {c: i for i, c in enumerate(combs)}
    X = np.zeros((len(sequencias), len(combs)), dtype=float)

    for i, seq in enumerate(sequencias):
        seq = ''.join([aa for aa in seq.upper() if aa in aminoacidos])
        total = 0
        for j in range(len(seq) - k + 1):
            kmer = seq[j:j+k]
            idx = comb_index.get(kmer)
            if idx is not None:
                X[i, idx] += 1
                total += 1
        if total > 0:
            X[i] /= total

    print("🔎 Valores mínimos e máximos de X:", X.min(), X.max())
    print("🔎 Linhas totalmente zeradas:", np.sum(np.all(X == 0, axis=1)))
    return X, combs

# ==========================================================

def aplicar_pca(X, n_comp=2):
    pca = PCA(n_components=n_comp)
    X_pca = pca.fit_transform(X)
    print("📊 Variância explicada pelo PCA:", pca.explained_variance_ratio_)
    print("📊 Faixa de valores em X_pca:", X_pca.min(), "a", X_pca.max())
    return X_pca

# ==========================================================

def avaliar_clusters(X_pca, y_true):
    resultados = []
    algoritmos = {
        "KMeans": KMeans(n_clusters=3, random_state=42),
        "Agglomerative": AgglomerativeClustering(n_clusters=3),
    }

    for nome, modelo in algoritmos.items():
        try:
            labels = modelo.fit_predict(X_pca)
            if len(set(labels)) > 1:
                sil = silhouette_score(X_pca, labels)
                dbs = davies_bouldin_score(X_pca, labels)
                f1 = f1_score(y_true, labels % len(np.unique(y_true)), average='macro')
                resultados.append([nome, sil, dbs, f1])
            else:
                resultados.append([nome, 0, 0, 0])
        except Exception as e:
            print(f"⚠️ Erro com {nome}: {e}")
            resultados.append([nome, 0, 0, 0])
    return pd.DataFrame(resultados, columns=["Algoritmo", "Silhouette", "Davies-Bouldin", "F1"])

# ==========================================================

def salvar_resultados(df, X_pca, labels, nome_melhor):
    output_csv = os.path.join(os.path.dirname(__file__), "..", "resultados_clusters.csv")
    df.to_csv(output_csv, index=False)
    print(f"\n✅ CSV criado: {output_csv}")

    plt.figure(figsize=(8,6))
    plt.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap='tab10', s=50)
    plt.title(f"Clusters de Proteínas - {nome_melhor}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    output_png = os.path.join(os.path.dirname(__file__), "..", "clusters_pca.png")
    plt.savefig(output_png, dpi=300)
    plt.close()
    print(f"✅ Gráfico criado: {output_png}")

# ==========================================================

if __name__ == "__main__":
    caminho_fasta = "../data/astral.fasta"

    if not os.path.exists(caminho_fasta):
        print("❌ Erro: arquivo 'astral.fasta' não encontrado em /data/")
        exit()

    print("🔹 Lendo arquivo FASTA (100 sequências)...")
    sequencias, classes = ler_fasta(caminho_fasta, limite=100)

    print(f"🔹 {len(sequencias)} sequências únicas carregadas.")
    if len(sequencias) < 5:
        print("⚠️ Pouca variedade nas sequências! Tente aumentar o limite no código.")
    
    print("🔹 Gerando k-mers (tamanho 3)...")
    X, _ = gerar_kmers(sequencias, k=3)

    print("🔹 Aplicando PCA...")
    X_pca = aplicar_pca(X, n_comp=2)

    print("🔹 Rodando algoritmos de clustering...")
    df_resultados = avaliar_clusters(X_pca, pd.factorize(classes)[0])

    df_resultados["score_total"] = df_resultados["Silhouette"] + df_resultados["F1"]
    melhor = df_resultados.loc[df_resultados["score_total"].idxmax()]
    nome_melhor = melhor["Algoritmo"]
    print("\n🏆 Melhor algoritmo:", nome_melhor)
    print(df_resultados)

    modelos = {
        "KMeans": KMeans(n_clusters=3, random_state=42),
        "Agglomerative": AgglomerativeClustering(n_clusters=3),
    }
    labels = modelos[nome_melhor].fit_predict(X_pca)

    salvar_resultados(df_resultados, X_pca, labels, nome_melhor)

    print("\n✅ Pipeline finalizado! CSV e gráfico prontos para apresentação.")
