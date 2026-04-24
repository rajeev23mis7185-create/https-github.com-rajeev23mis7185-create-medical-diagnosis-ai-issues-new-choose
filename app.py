
from flask import Flask, render_template, request, jsonify
import os
from diagnosis_engine import diagnose
from knowledge_base import disease_frames, symptom_weights, build_semantic_network


app = Flask(__name__)



G = build_semantic_network(disease_frames, symptom_weights)

# ── Pre-compute stats we'll show in the UI ──
all_symptoms = sorted(set(
    symptom.lower()
    for frame in disease_frames.values()
    for symptom in frame["symptoms"]
))

@app.route("/")
def index():
    """
    The home page route.
    When the user visits http://localhost:5000/
    Flask calls this function and returns the HTML page.
    """
    stats = {
        "disease_count": len(disease_frames),
        "symptom_count": len(all_symptoms),
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
    }
    return render_template("index.html", stats=stats)


@app.route("/api/diagnose", methods=["POST"])
def api_diagnose():
    """
    The diagnosis API endpoint.
    The browser sends symptoms here as JSON, and we return diagnosis results as JSON.
    """

    # ── Read the JSON body sent by the browser ──
    data = request.get_json()
    if not data or "symptoms" not in data:
        return jsonify({"error": "No symptoms provided"}), 400

    symptoms_input = data["symptoms"]
    # symptoms_input is now a Python list like ["fever", "cough", "headache"]

    if not isinstance(symptoms_input, list) or len(symptoms_input) == 0:
        return jsonify({"error": "Symptoms must be a non-empty list"}), 400

    # ── Run the diagnosis engine(python code) ──
    results = diagnose(symptoms_input, G)
    top_results = results[:5]
    # Limit to top 5 matches
    # ── Build semantic network evidence for each result ──
    for result in top_results:
        evidence = []
        for symptom in result["matched_symptoms"]:
            if G.has_edge(result["disease"], symptom):
                # Check if this disease→symptom edge exists in the graph.
                edge_data = G.get_edge_data(result["disease"], symptom)
                evidence.append({
                    "from": result["disease"],
                    "relation": edge_data.get("relation", "has_symptom"),
                    "to": symptom,
                    "weight": edge_data.get("weight", 3)
                    # Include the symptom severity weight for display.
                })
        result["evidence"] = evidence
        # We add the evidence list back onto the result dict.

    # Low-confidence hint: top score under threshold — results stay listed, but UI can warn.
    _LOW_CONFIDENCE_THRESHOLD = 5.0
    _LOW_CONFIDENCE_MESSAGE = (
        "Low confidence diagnosis. Please provide more symptoms."
    )
    top_score = top_results[0]["score"] if top_results else 0.0
    low_confidence = bool(top_results and top_score < _LOW_CONFIDENCE_THRESHOLD)

    return jsonify({
        "success": True,
        "input_symptoms": symptoms_input,
        "results": top_results,
        "total_matched": len(results),
        "low_confidence": low_confidence,
        "low_confidence_message": _LOW_CONFIDENCE_MESSAGE if low_confidence else "",
    })


@app.route("/api/symptoms", methods=["GET"])
def api_symptoms():
    """
    Returns the full list of known symptoms.
    The frontend uses this to power the autocomplete dropdown —
    as the user types, it suggests matching symptoms from this list.
    """
    query = request.args.get("q", "").lower().strip()

    if query:
        # Filter symptoms that contain the search string anywhere in the name.
        filtered = [s for s in all_symptoms if query in s.lower()][:15]
        # [:15] limits to 15 suggestions maximum — enough for a dropdown.
    else:
        filtered = all_symptoms[:20]
        # If no query, return first 20 symptoms as default suggestions.

    return jsonify({"symptoms": filtered})


@app.route("/api/disease/<disease_name>", methods=["GET"])
def api_disease_detail(disease_name):
    """
    Returns full details about a specific disease.
    Called when the user clicks "Learn More" on a diagnosis result.
    
    <disease_name> is a URL variable — Flask extracts it and passes it as a parameter.
    e.g., GET /api/disease/Malaria → disease_name = "Malaria"
    """
    # Search for the disease (case-insensitive matching)
    found = None
    for name, frame in disease_frames.items():
        if name.lower() == disease_name.lower():
            found = (name, frame)
            break

    if not found:
        return jsonify({"error": "Disease not found"}), 404
        # 404 is the HTTP status code for "Not Found".

    name, frame = found

    # Get all neighbour nodes from the semantic network
    neighbors = []
    for neighbor in G.neighbors(name):
        # G.neighbors(name) gives all nodes this disease has edges TO.
        edge = G.get_edge_data(name, neighbor)
        neighbors.append({
            "node": neighbor,
            "relation": edge.get("relation", "related_to"),
            "node_type": G.nodes[neighbor].get("node_type", "unknown")
        })

    return jsonify({
        "name": name,
        "frame": frame,
        "network_connections": neighbors
        # This sends the full frame + all graph connections to the browser.
    })


# ── Run the server ──
if __name__ == "__main__":
    # It starts the Flask development server.
    print("\n  MedAssist is running!")
    print("  Open your browser and go to: http://localhost:5000\n")
    app.run(debug=True, port=5000)