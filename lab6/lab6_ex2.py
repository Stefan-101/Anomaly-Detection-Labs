import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from lab6_ex1 import egonet_features, oddball_score, draw

rng = np.random.default_rng(0)

R = nx.random_regular_graph(3, 100, seed=0)
C = nx.connected_caveman_graph(10, 20)
G = nx.union(R, C, rename=("R", "C"))

r_nodes = [n for n in G if n.startswith("R")]
c_nodes = [n for n in G if n.startswith("C")]
for _ in range(20):
    G.add_edge(rng.choice(r_nodes), rng.choice(c_nodes))
print("connected:", nx.is_connected(G))

egonet_features(G)
nodes, score, x, y = oddball_score(G, "N", "E")
top = draw(G, nodes, score, 10, "Ex 2.1 - top 10 (cliques)")
print(" top 10:", sorted(top))

G = nx.union(nx.random_regular_graph(3, 100, seed=1),
             nx.random_regular_graph(5, 100, seed=2), rename=("A", "B"))
for u, v in G.edges:
    G.add_edge(u, v, weight=1)

heavy = rng.choice(list(G.nodes), 2, replace=False)
for h in heavy:
    for u, v in nx.ego_graph(G, h).edges:
        G[u][v]["weight"] += 10
print("planted heavy nodes:", heavy)

egonet_features(G)
nodes, score, x, y = oddball_score(G, "E", "W")
top = draw(G, nodes, score, 4, "heavy vicinity")
print(sorted(top))

plt.show()
