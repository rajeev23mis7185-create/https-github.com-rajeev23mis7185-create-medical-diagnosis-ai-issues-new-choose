import math
from collections import Counter, deque

from knowledge_base import (
    disease_frames,
    symptom_weights,
    build_semantic_network,
)

# Largest symptom-list size in the knowledge base (used to normalise breadth_factor).
_MAX_DISEASE_SYMPTOM_COUNT = max(
    len(frame["symptoms"]) for frame in disease_frames.values()
)
if _MAX_DISEASE_SYMPTOM_COUNT < 1:
    _MAX_DISEASE_SYMPTOM_COUNT = 1

_NUM_DISEASES = len(disease_frames)
# How many diseases list each symptom (for IDF-style damping of very common “bridge” symptoms).
_SYMPTOM_DISEASE_COUNT = Counter()
for _fname, _frame in disease_frames.items():
    for _sx in _frame["symptoms"]:
        _SYMPTOM_DISEASE_COUNT[_sx.lower()] += 1

#Give less importance to very common symptoms
def _idf_bridge_discount(symptom_name):
    df = _SYMPTOM_DISEASE_COUNT.get(symptom_name, 1)
    return math.log((_NUM_DISEASES + 1) / (df + 1)) / math.log(_NUM_DISEASES + 1)

#convert score to label
def _confidence_label_from_score(score):
    
    if score < 5:
        return "low"
    if score < 20:
        return "medium"
    return "high"



_semantic_graph = None


def _get_semantic_graph():

    global _semantic_graph
    if _semantic_graph is None:
        _semantic_graph = build_semantic_network(disease_frames, symptom_weights)
    return _semantic_graph


def get_related_symptoms(symptom, G):

    related = set()
    if G is None or not G.has_node(symptom):
        return related
    for disease in G.predecessors(symptom):
        for other in G.successors(disease):
            if other != symptom:
                related.add(other)
    return related

#Find shortest connection in graph
def _shortest_path_len_symptom_to_targets(G, start_symptom, symptom_targets):
    
    targets = set(symptom_targets)
    if not targets or not G.has_node(start_symptom):
        return None, None
    if start_symptom in targets:
        return 0, start_symptom

    q = deque([(start_symptom, 0)])
    seen = {start_symptom}
    while q:
        node, dist = q.popleft()
        if node in targets:
            return dist, node

        node_type = G.nodes[node].get("node_type")
        if node_type == "symptom":
            for pred in G.predecessors(node):
                if pred not in seen:
                    seen.add(pred)
                    q.append((pred, dist + 1))
        elif node_type == "disease":
            for succ in G.successors(node):
                if succ not in seen:
                    seen.add(succ)
                    q.append((succ, dist + 1))
    return None, None


def _indirect_weight_for_symptom(user_symptom, disease_symptom_set, patient_symptom_set, G, base_weight):
    
    if user_symptom in disease_symptom_set:
        return 0.0, None
    indirect_targets = disease_symptom_set - patient_symptom_set
    if not indirect_targets:
        return 0.0, None
    dist, hit = _shortest_path_len_symptom_to_targets(G, user_symptom, indirect_targets)
    if dist is None or dist != 2 or hit is None:
        return 0.0, None
    partial = 0.5 * base_weight * (2.0 / float(dist))
  
    partial *= _idf_bridge_discount(user_symptom) * _idf_bridge_discount(hit)
    detail = {
        "user_symptom": user_symptom,
        "linked_via": hit,
        "path_length": dist,
    }
    return partial, detail


def diagnose(patient_symptoms, graph=None):
    
    G = graph if graph is not None else _get_semantic_graph()

    # Normalise patient input
    patient_symptoms_lower = list(dict.fromkeys(
        s.lower().strip().replace(" ", "_") for s in patient_symptoms
    ))

    # Total severity weight of everything the user actually entered (denominator for input coverage).
    patient_input_weight_sum = sum(symptom_weights.get(s, 3) for s in patient_symptoms_lower)
    if patient_input_weight_sum <= 0:
        patient_input_weight_sum = 1.0

    results = []

    for disease_name, frame in disease_frames.items():
        disease_symptoms = [s.lower() for s in frame["symptoms"]]
        disease_symptom_set = set(disease_symptoms)
        patient_symptom_set = set(patient_symptoms_lower)

        matched = [s for s in patient_symptoms_lower if s in disease_symptoms]

        # ── Direct + indirect weighted contributions ──
        matched_weight_sum = 0.0
        indirect_symptoms = []

        for u in patient_symptoms_lower:
            w_u = float(symptom_weights.get(u, 3))
            if u in disease_symptom_set:
                matched_weight_sum += w_u
            else:
                partial, detail = _indirect_weight_for_symptom(
                    u, disease_symptom_set, patient_symptom_set, G, w_u
                )
                if partial > 0 and detail is not None:
                    matched_weight_sum += partial
                    indirect_symptoms.append(detail)

        if matched_weight_sum <= 0:
            continue

        total_weight_sum = sum(symptom_weights.get(s, 3) for s in disease_symptoms)

        if total_weight_sum == 0:
            disease_coverage = 0.0
        else:
            disease_coverage = matched_weight_sum / total_weight_sum

        input_coverage = matched_weight_sum / patient_input_weight_sum

        combined = (input_coverage ** 2) * disease_coverage

        # Breadth factor uses *direct* matched count only (unchanged behaviour).
        patient_symptom_count = len(patient_symptoms_lower)
        matched_symptom_count = len(matched)
        if matched_symptom_count < patient_symptom_count:
            breadth_factor = len(disease_symptoms) / _MAX_DISEASE_SYMPTOM_COUNT
            combined *= breadth_factor

        # Match-density penalty (soft): down-rank diseases that only hit a small fraction
        # of the user's *direct* symptom list — reduces false positives like "Paralysis"
        # ranking on vomiting alone when the user also entered body_pain.
        input_count = len(patient_symptoms_lower)
        matched_count = len(matched)
        if input_count > 0:
            match_ratio = matched_count / float(input_count)
            combined *= match_ratio
            # Extra dampening when there is only one direct match but the user gave several symptoms.
            if matched_count == 1 and input_count > 1:
                _SINGLE_DIRECT_MATCH_PENALTY = 0.4
                combined *= _SINGLE_DIRECT_MATCH_PENALTY

        final_score_pct = round(combined * 100, 1)

        results.append({
            "disease": disease_name,
            "score": final_score_pct,
            "matched_symptoms": matched,
            "indirect_symptoms": indirect_symptoms,
            "total_symptoms": len(disease_symptoms),
            "severity": frame["severity"],
            "confidence_label": _confidence_label_from_score(final_score_pct),
            "description": frame.get("description", ""),
        })

    results.sort(key=lambda x: (
        -x["score"],
        -len(x["matched_symptoms"]),
        -sum(symptom_weights.get(s, 3) for s in x["matched_symptoms"]),
    ))
    return results
