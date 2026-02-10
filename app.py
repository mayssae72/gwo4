import streamlit as st
import networkx as nx
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from graph_generator import GraphGenerator
from gwo_pathfinder import ParallelGWOPathfinder
import time
import io

def normalize_data(df):
    """Normalise les colonnes distance et charge entre 0 et 1"""
    df_normalized = df.copy()
    df_normalized['distance'] = (df['distance'] - df['distance'].min()) / (df['distance'].max() - df['distance'].min())
    df_normalized['charge'] = (df['charge'] - df['charge'].min()) / (df['charge'].max() - df['charge'].min())
    return df_normalized

def load_graph_from_csv(file, normalize=False):
    """Charge un graphe à partir d'un fichier CSV avec option de normalisation"""
    df = pd.read_csv(file)
    
    if normalize:
        df = normalize_data(df)
    
    G = nx.Graph()
    
    # Ajouter les arêtes et leurs attributs
    for _, row in df.iterrows():
        G.add_edge(
            int(row['source']), 
            int(row['target']),
            distance=float(row['distance']),
            charge=float(row['charge'])
        )
    
    return G


def create_graph_visualization(graph, optimal_path=None, source=None, dest=None):
    """Crée une visualisation interactive du graphe avec Plotly"""
    pos = nx.spring_layout(graph, dim=2)
    
    # Créer deux traces séparées pour les arêtes normales et optimales
    regular_edge_x, regular_edge_y = [], []
    optimal_edge_x, optimal_edge_y = [], []
    edge_labels_x, edge_labels_y = [], []
    edge_labels = []
    
    # Créer un ensemble des arêtes du chemin optimal pour une recherche plus rapide
    optimal_edges = set()
    if optimal_path:
        for i in range(len(optimal_path)-1):
            optimal_edges.add((optimal_path[i], optimal_path[i+1]))
            optimal_edges.add((optimal_path[i+1], optimal_path[i]))  # Ajouter les deux directions
    
    for edge in graph.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        
        # Calculer le point médian pour le label
        mid_x = (x0 + x1) / 2
        mid_y = (y0 + y1) / 2
        edge_labels_x.append(mid_x)
        edge_labels_y.append(mid_y)
        
        # Préparer le texte du label
        distance = graph[edge[0]][edge[1]]['distance']
        charge = graph[edge[0]][edge[1]]['charge']
        edge_labels.append(f"D:{distance:.1f}<br>C:{charge:.1f}")
        
        # Séparer les arêtes optimales des arêtes normales
        if (edge[0], edge[1]) in optimal_edges:
            optimal_edge_x.extend([x0, x1, None])
            optimal_edge_y.extend([y0, y1, None])
        else:
            regular_edge_x.extend([x0, x1, None])
            regular_edge_y.extend([y0, y1, None])
    
    # Trace pour les arêtes normales
    regular_edge_trace = go.Scatter(
        x=regular_edge_x,
        y=regular_edge_y,
        line=dict(width=1, color='#888'),
        hoverinfo='none',
        mode='lines',
        name='Arêtes'
    )
    
    # Trace pour les arêtes du chemin optimal
    optimal_edge_trace = None
    if optimal_path:
        optimal_edge_trace = go.Scatter(
            x=optimal_edge_x,
            y=optimal_edge_y,
            line=dict(width=2, color='yellow'),
            hoverinfo='none',
            mode='lines',
            name='Chemin optimal'
        )
    
    # Trace pour les labels des arêtes
    edge_labels_trace = go.Scatter(
        x=edge_labels_x,
        y=edge_labels_y,
        mode='text',
        text=edge_labels,
        textposition='middle center',
        hoverinfo='none',
        textfont=dict(
            size=8,
            color='black'
        ),
        name='Labels'
    )
    
    # Traces pour les nœuds
    node_x, node_y = [], []
    node_colors = []
    node_sizes = []
    node_text = []
    
    for node in graph.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        if node == source:
            node_colors.append('#00ff00')
            node_sizes.append(15)
            node_text.append(f'Source ({node})')
        elif node == dest:
            node_colors.append('#ff0000')
            node_sizes.append(15)
            node_text.append(f'Destination ({node})')
        else:
            node_colors.append('#1f77b4')
            node_sizes.append(10)
            node_text.append(f'Node {node}')
    
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        hoverinfo='text',
        text=node_text,
        textposition='bottom center',
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line_width=2
        ),
        name='Nœuds'
    )
    
    # Créer la figure
    data = [regular_edge_trace, edge_labels_trace, node_trace]
    if optimal_edge_trace:
        data.insert(1, optimal_edge_trace)
    
    fig = go.Figure(data=data)
    
    fig.update_layout(
        title="Visualisation du graphe",
        showlegend=True,
        hovermode='closest',
        margin=dict(b=20,l=5,r=5,t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        width=800,
        height=600
    )
    
    return fig

def main():
    st.title("Optimisation de chemin avec GWO simplifié")
    
    # État de l'application
    if 'graph' not in st.session_state:
        st.session_state.graph = None
        st.session_state.optimal_path = None
    
    # Section de génération/chargement du graphe
    st.header("1. Création ou chargement du graphe")
    
    tab1, tab2 = st.tabs(["Générer un graphe", "Charger depuis CSV"])
    
    with tab1:
        n_nodes = st.number_input("Nombre de nœuds", min_value=2, value=200)
        density = st.slider("Densité du graphe", 0.1, 1.0, 0.3)
        
        if st.button("Générer le graphe"):
            with st.spinner("Génération du graphe en cours..."):
                generator = GraphGenerator(n_nodes, density)
                generator.generate()
                st.session_state.graph = generator.get_graph()
                
                # Sauvegarder en CSV et proposer le téléchargement
                csv = generator.edges_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Télécharger le graphe (CSV)",
                    data=csv,
                    file_name="graph_data.csv",
                    mime="text/csv"
                )
    
    with tab2:
        uploaded_file = st.file_uploader("Choisir un fichier CSV", type="csv")
        if uploaded_file is not None:
            # Ajouter l'option de normalisation
            normalize = st.checkbox("Normaliser les distances et charges (0-1)")
            
            # Charger le graphe avec ou sans normalisation
            st.session_state.graph = load_graph_from_csv(uploaded_file, normalize)
            
            # Afficher un message de succès approprié
            if normalize:
                st.success("Graphe chargé et normalisé avec succès!")
            else:
                st.success("Graphe chargé avec succès!")
    # Afficher le graphe si disponible
    if st.session_state.graph:
        st.header("2. Visualisation du graphe")
        nodes = list(st.session_state.graph.nodes())
        
        col1, col2 = st.columns(2)
        with col1:
            source = st.selectbox("Nœud source", nodes, key='source')
        with col2:
            destination = st.selectbox("Nœud destination", nodes, key='dest')
        
        # Afficher le graphe avec source et destination
        fig = create_graph_visualization(
            st.session_state.graph,
            st.session_state.optimal_path,
            source,
            destination
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Section d'optimisation
        st.header("3. Recherche du chemin optimal")
        
        col1, col2 = st.columns(2)
        with col1:
            w_distance = st.slider("Poids de la distance", 0.0, 1.0, 0.5)
        with col2:
            w_charge = st.slider("Poids de la charge", 0.0, 1.0, 0.5)
        
        if st.button("Trouver le chemin optimal"):
            with st.spinner("Recherche du chemin optimal en cours..."):
                try:
                    pathfinder = ParallelGWOPathfinder(
                        st.session_state.graph,
                        source,
                        destination,
                        w_distance,
                        w_charge
                    )
                    
                    result = pathfinder.find_path()
                    st.session_state.optimal_path = result['path']
                    
                    # Afficher les résultats
                    st.success("Chemin optimal trouvé!")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Nombre de nœuds", len(result['path']))
                    with col2:
                        st.metric("Distance totale", f"{result['total_distance']:.3f}")
                    with col3:
                        st.metric("Charge totale", f"{result['total_charge']:.3f}")
                    with col4:
                        st.metric("Fitness", f"{result['fitness']:.3f}")
                    
                    st.metric("Temps d'exécution", f"{result['execution_time']:.3f} secondes")
                    
                    # Mettre à jour la visualisation
                    fig = create_graph_visualization(
                        st.session_state.graph,
                        result['path'],
                        source,
                        destination
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Erreur lors de la recherche du chemin: {str(e)}")

if __name__ == "__main__":
    main()