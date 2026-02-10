import networkx as nx
import random
import numpy as np
import time
from multiprocessing import Pool, cpu_count
from functools import partial

class ParallelGWOPathfinder:
    """
    Implémentation parallélisée de l'algorithme Grey Wolf Optimizer (GWO) pour la recherche de chemin
    dans un graphe avec optimisation de distance et charge.
    
    Attributes:
        graph (nx.Graph): Graphe NetworkX sur lequel effectuer la recherche
        source (int): Nœud de départ
        dest (int): Nœud d'arrivée
        w_distance (float): Poids accordé au critère de distance (entre 0 et 1)
        w_charge (float): Poids accordé au critère de charge (entre 0 et 1)
        n_wolves (int): Taille de la population de loups
        max_iter (int): Nombre maximum d'itérations
        n_processes (int): Nombre de processus pour la parallélisation
    """
    
    def __init__(self, graph, source, dest, w_distance=0.5, w_charge=0.5,
                 n_wolves=30, max_iter=50, n_processes=None):

        self.graph = graph
        self.source = source
        self.dest = dest
        self.w_distance = w_distance
        self.w_charge = w_charge
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.n_processes = n_processes or cpu_count()
        
        # Vérification de l'existence d'un chemin
        if not nx.has_path(self.graph, self.source, self.dest):
            raise ValueError(f"Aucun chemin n'existe entre le nœud {source} et le nœud {dest}")
        
        # Calcul préalable du plus court chemin pour optimisation
        self.shortest_path = list(nx.shortest_path(self.graph, self.source, self.dest))

    def _evaluate_path(self, path):
        """
        Évalue un chemin selon les critères de distance et de charge.
        """
        try:
            total_distance = total_charge = 0
            
            # Calcul des métriques pour chaque arête du chemin
            for i in range(len(path) - 1):
                if not self.graph.has_edge(path[i], path[i+1]):
                    return float('inf'), float('inf'), float('inf')
                    
                edge = self.graph[path[i]][path[i + 1]]
                total_distance += edge['distance']
                total_charge += edge['charge']
                
            # Calcul du score composite
            fitness = (self.w_distance * total_distance + 
                      self.w_charge * total_charge)
            
            return fitness, total_distance, total_charge
        except Exception as e:
            print(f"Erreur lors de l'évaluation du chemin: {str(e)}")
            return float('inf'), float('inf'), float('inf')

    def _generate_random_path_worker(self, _):
        """
        Génère un chemin aléatoire valide du nœud source au nœud destination.
        
        """
        try:
            path = [self.source]
            visited = {self.source}
            max_attempts = len(self.graph.nodes) * 2
            attempts = 0
            
            # Construction progressive du chemin
            while path[-1] != self.dest and attempts < max_attempts:
                current = path[-1]
                neighbors = list(self.graph.neighbors(current))
                valid_neighbors = [n for n in neighbors if n not in visited]
                
                if not valid_neighbors:
                    # Si impasse, utiliser le plus court chemin comme solution de repli
                    suffix = self.shortest_path[self.shortest_path.index(current):]
                    path.extend(suffix[1:])
                    break
                else:
                    next_node = random.choice(valid_neighbors)
                    path.append(next_node)
                    visited.add(next_node)
                
                attempts += 1
            
            # Validation finale du chemin
            if path[-1] == self.dest and all(self.graph.has_edge(path[i], path[i+1]) 
                                           for i in range(len(path)-1)):
                return path
            
            return self.shortest_path
        except Exception:
            return self.shortest_path

    def _parallel_generate_population(self, pool):
        """
        Génère la population initiale de loups en parallèle.
        """
        wolves = pool.map(self._generate_random_path_worker, range(self.n_wolves))
        return [wolf for wolf in wolves if wolf is not None]

    def _update_wolf(self, wolf_data):
        """
        Met à jour la position d'un loup selon l'algorithme GWO.
        """
        wolf, alpha, beta, delta, a = wolf_data
        
        # Calcul des coefficients pour chaque leader
        A1, C1 = self._calculate_gwo_coefficients(a)
        A2, C2 = self._calculate_gwo_coefficients(a)
        A3, C3 = self._calculate_gwo_coefficients(a)
        
        # Génération des chemins candidats
        path1 = self._get_neighbor_path(wolf, alpha, A1, C1)
        path2 = self._get_neighbor_path(wolf, beta, A2, C2)
        path3 = self._get_neighbor_path(wolf, delta, A3, C3)
        
        # Sélection du meilleur chemin
        paths = [path1, path2, path3]
        scores = [self._evaluate_path(p)[0] for p in paths]
        return paths[np.argmin(scores)]

    def _calculate_gwo_coefficients(self, a):
        """
        Calcule les coefficients A et C utilisés dans l'algorithme GWO.
        """
        r1 = random.random()
        r2 = random.random()
        A = 2 * a * r1 - a  # Coefficient de convergence/divergence
        C = 2 * r2          # Coefficient de pondération aléatoire
        return A, C

    def _get_neighbor_path(self, current_path, leader_path, A, C):
        """
        Génère un nouveau chemin en combinant le chemin actuel avec un chemin leader.

        """
        try:
            if abs(A) < 1:  # Exploitation
                split_point = random.randint(1, len(current_path)-1)
                if C > 1:
                    return leader_path[:split_point] + current_path[split_point:]
                else:
                    return current_path[:split_point] + leader_path[split_point:]
            else:  # Exploration
                return self._generate_random_path_worker(None)
        except:
            return current_path

    def find_path(self):
        """
        Exécute l'algorithme GWO parallélisé pour trouver le meilleur chemin.
        
        """
        start_time = time.time()
        
        with Pool(processes=self.n_processes) as pool:
            # Initialisation de la population
            wolves = self._parallel_generate_population(pool)
            
            if not wolves:
                raise ValueError("Impossible de générer des chemins valides")
            
            best_path = wolves[0]
            best_score = float('inf')
            best_distance = best_charge = 0
            
            # Boucle principale d'optimisation
            for iter in range(self.max_iter):
                # Mise à jour du coefficient de contrôle
                a = 2 * (1 - iter/self.max_iter)
                
                # Évaluation parallèle de la population
                evaluations = pool.map(self._evaluate_path, wolves)
                scores = [e[0] for e in evaluations]
                
                # Sélection des leaders
                sorted_indices = sorted(range(len(scores)), key=lambda k: scores[k])
                alpha_idx, beta_idx, delta_idx = sorted_indices[:3]
                
                # Mise à jour du meilleur résultat
                if scores[alpha_idx] < best_score:
                    best_score = scores[alpha_idx]
                    best_path = wolves[alpha_idx]
                    best_distance = evaluations[alpha_idx][1]
                    best_charge = evaluations[alpha_idx][2]
                
                # Mise à jour parallèle de la population
                wolf_data = [(wolf, wolves[alpha_idx], wolves[beta_idx], 
                            wolves[delta_idx], a) for wolf in wolves]
                wolves = pool.map(self._update_wolf, wolf_data)

        if best_score == float('inf'):
            raise ValueError("Aucun chemin valide trouvé")

        return {
            'path': best_path,
            'fitness': best_score,
            'total_distance': best_distance,
            'total_charge': best_charge,
            'execution_time': time.time() - start_time
        }