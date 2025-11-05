This project provides a simple email labeling StateGraph (LangGraph-like) implementation.

Files:
- langgraph_core.py: minimal StateGraph primitive used by the graph
- utils.py: core labeling functions (rule-based and ML helpers)
- graph.py: builds the StateGraph with nodes for load/train/predict/save
- app.py: compiled runner for the graph
- label_agent.py: original single-file prototype (kept for reference)
- requirements.txt: Python dependencies

Usage (rule-based):
python app.py -i emails.json -o labeled.json

Usage (ml):
python app.py -m ml -t train.json -i emails.json --model-out model.pkl -o labeled.json
