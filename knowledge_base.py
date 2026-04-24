import networkx as nx
from dataset_loader import load_disease_symptom_dataset

# ── Load frames ──
disease_frames, symptom_weights = load_disease_symptom_dataset(
    dataset_path="data/dataset.csv",
    description_path="data/symptom_Description.csv",
    severity_path="data/symptom_severity.csv"
)



def build_semantic_network(frames, weights=None):

    G = nx.DiGraph()
   

    for disease_name, frame in frames.items():
        G.add_node(disease_name,
                   node_type="disease",
                   severity=frame["severity"],
                   description=frame.get("description", ""))
        

        for symptom in frame["symptoms"]:
            weight = weights.get(symptom, 3) if weights else 3
           
            G.add_node(symptom,
                       node_type="symptom",
                       weight=weight)
           

            G.add_edge(disease_name, symptom,
                       relation="has_symptom",
                       weight=weight)
           

    return G