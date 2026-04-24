import pandas as pd     
import os 

def load_disease_symptom_dataset(dataset_path="data/dataset.csv",
                                  description_path="data/symptom_Description.csv",
                                  severity_path="data/symptom_severity.csv"):

    
    df = pd.read_csv(dataset_path)
    df.columns = df.columns.str.strip()

    
    desc_df = pd.read_csv(description_path)
    desc_df.columns = desc_df.columns.str.strip()

    # Build a quick lookup dictionary: {"Malaria": "Malaria is a disease caused by..."}
    description_map = dict(zip(desc_df["Disease"].str.strip(),
                               desc_df["Description"].str.strip()))
    
    sev_df = pd.read_csv(severity_path)
    sev_df.columns = sev_df.columns.str.strip()

    # Build lookup: {"fever": 4, "vomiting": 5, ...}
    symptom_weights = dict(zip(
        sev_df["Symptom"].str.strip().str.lower().str.replace(" ", "_"),
        sev_df["weight"]
    )) 
    

    

    symptom_columns = [col for col in df.columns if col.startswith("Symptom_")]
    

    # Build disease_frames from the DataFrame
    disease_frames = {}
    grouped = df.groupby("Disease")
    
    for disease_name, group in grouped:
        
        # group = a mini-DataFrame containing only rows for a disease
        disease_name = disease_name.strip()
        symptoms = []
        for col in symptom_columns:
            
            values = group[col].dropna().str.strip().str.lower().tolist()
            symptoms.extend(values)
           
        seen = set()
        unique_symptoms = []
        for s in symptoms:
            if s not in seen and s != "":
                seen.add(s)
                unique_symptoms.append(s)

        

        # Build the frame for this disease
        disease_frames[disease_name] = {
            "name": disease_name,
            "symptoms": unique_symptoms,
            "description": description_map.get(disease_name, "No description available."),
            "severity": infer_severity(unique_symptoms, symptom_weights),
            "caused_by": "See medical literature",
            # The dataset doesn't include causes, so we use a placeholder.
            "treatment": []
        }

    print(f"Loaded {len(disease_frames)} diseases from dataset.")
    print(f"Loaded {len(symptom_weights)} symptom weights.")
    return disease_frames, symptom_weights


def infer_severity(symptoms, symptom_weights):
    """
    Calculates an overall severity label for a disease
    based on the average weight of its symptoms.
    """
    if not symptoms:
        return "unknown"
    weights = [symptom_weights.get(s, 3) for s in symptoms]
    avg_weight = sum(weights) / len(weights)
   
    if avg_weight >= 5:
        return "high"
    elif avg_weight >= 3:
        return "medium"
    else:
        return "low"
    