import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import LocalOutlierFactor


def egonet_features(G):
    feats = {}
    for n in G.nodes:
        ego = nx.ego_graph(G, n)
        A = nx.to_numpy_array(ego, weight="weight")
        feats[n] = {
            "N": G.degree(n),
            "E": ego.number_of_edges(),
            "W": ego.size(weight="weight"),
            "L": np.linalg.eigh(A)[0][-1],
        }
    nx.set_node_attributes(G, feats)


def oddball_score(G, xkey, ykey):
    nodes = list(G.nodes)
    x = np.array([G.nodes[n][xkey] for n in nodes], dtype=float)
    y = np.array([G.nodes[n][ykey] for n in nodes], dtype=float)

    logx = np.log(x).reshape(-1, 1)
    lin_regr = LinearRegression()
    lin_regr.fit(logx, np.log(y))
    pred = np.exp(lin_regr.predict(logx))
    score = np.maximum(y, pred) / np.minimum(y, pred) * np.log(np.abs(y - pred) + 1)
    return nodes, score, x, y


def draw(G, nodes, score, k, title):
    top = set(np.array(nodes)[np.argsort(-score)[:k]])
    colors = ["red" if n in top else "blue" for n in G.nodes]
    plt.figure(figsize=(8, 8))
    nx.draw(G, node_color=colors, node_size=20, width=0.2, pos=nx.spring_layout(G, seed=0))
    plt.title(title)
    return top



edges = np.loadtxt("ca-AstroPh.txt", dtype=int, max_rows=1500)
G = nx.Graph()
for u, v in edges:
    if G.has_edge(u, v):
        G.add_edge(u, v, weight=G[u][v]["weight"] + 1)
    else:
        G.add_edge(u, v, weight=1)
print("nodes:", G.number_of_nodes(), "edges:", G.number_of_edges())

egonet_features(G)
nodes, score, x, y = oddball_score(G, "N", "E")

top = draw(G, nodes, score, 10, "OddBall E vs N")
print("top 10:", [(G.nodes[n]["N"], G.nodes[n]["E"]) for n in top])

features = np.c_[np.log(x), np.log(y)]
lof = LocalOutlierFactor(n_neighbors=20).fit(features)
lof_score = -lof.negative_outlier_factor_

def minmax(s):
    return (s - s.min()) / (s.max() - s.min())

combined = minmax(score) + minmax(lof_score)
top2 = draw(G, nodes, combined, 10, "OddBall + LOF")
print("nodes in both:", len(top & top2))

plt.show()
