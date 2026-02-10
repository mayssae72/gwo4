import numpy as np
import pandas as pd
import networkx as nx
import random

class GraphGenerator:
    def __init__(self, n_nodes, density=0.3):
        """
        Initialise le générateur de graphe
        :param n_nodes: Nombre de nœuds
        :param density: Densité du graphe (proportion d'arêtes)
        """
        self.n_nodes = n_nodes
        self.density = density
        self.graph = None
        self.edges_df = None
        
    def generate(self):
        """Génère un graphe aléatoire connecté"""
        # Créer un graphe aléatoire
        self.graph = nx.random_geometric_graph(self.n_nodes, self.density)
        
        # S'assurer que le graphe est connecté
        while not nx.is_connected(self.graph):
            self.graph = nx.random_geometric_graph(self.n_nodes, self.density)
            
        # Ajouter les attributs aléatoires aux arêtes
        edges_data = []
        for (u, v) in self.graph.edges():
            distance = random.uniform(0.1, 1.0)
            charge = random.uniform(0.1, 1.0)
            self.graph[u][v]['distance'] = distance
            self.graph[u][v]['charge'] = charge
            edges_data.append({
                'source': u,
                'target': v,
                'distance': distance,
                'charge': charge
            })
            
        # Créer un DataFrame pour les arêtes
        self.edges_df = pd.DataFrame(edges_data)
        
    def save_to_csv(self, filename='graph_data.csv'):
        """Sauvegarde les données du graphe dans un fichier CSV"""
        self.edges_df.to_csv(filename, index=False)
        
    def get_graph(self):
        """Retourne le graphe NetworkX"""
        return self.graph