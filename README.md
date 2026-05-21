# Tag Extraction System

A small multi-method entity/tag extraction pipeline that combines LLM-based, spaCy, and gazetteer methods to extract and aggregate key tags from publications.

**Features**
- Combines three extraction methods: LLM, spaCy transformer model, and regex-based gazetteer.
- Aggregates and filters results using a structured-output LLM step.
- Configurable via `Config/config.yaml` and gazetteer entries in `Config/gazette_entities.yaml`.

**Prerequisites**
- Linux / macOS / Windows with Python 3.10+ (3.12 used in development).
- A working Python virtual environment.
- API key for the LLM provider used (set `GROQ_API_KEY` for Groq in `.env` or environment).

**Quick Setup**
1. Create & activate a virtual environment (from project root):

```bash
python3 -m venv ./venv
source ./venv/bin/activate
```

2. Install Python dependencies:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

3. (Optional) If spaCy model isn't installed automatically, install it:

```bash
python3 -m pip install en_core_web_trf
python3 -m python -m spacy download en_core_web_trf
```

4. Set required environment variables (example using Groq):

```bash
export GROQ_API_KEY="your_api_key_here"
# or create a .env file with GROQ_API_KEY=value
```

**Run the demo**
From the project root:

```bash
cd code
python3 run_graph.py
```

This runs the multi-node extraction graph and prints aggregated entities to the console. Results are collected in memory and can be extended to write to `Outputs/`.

**Project layout**
- `code/` — main code: `run_graph.py`, `nodes.py`, `tools.py`, `llm.py`, etc.
- `Config/` — YAML configs: `config.yaml`, `gazette_entities.yaml`, `reasoning_strategies.yaml`.
- `Data/` — example publications (Markdown) for testing.
- `Outputs/` — (empty) intended for exportable results.
- `requirements.txt` — pinned dependencies used for development.

**Configuration notes**
- Make sure `Config/config.yaml` contains `entity_extraction.entity_types` as a YAML list (not a block string). Example:

```yaml
entity_extraction:
  entity_types:
    - algorithm
    - dataset
    - framework
    - task
    - method
    - metric
```

- Adjust `max_entites` (note spelling used in code) in `Config/config.yaml` if you want a different aggregation cap.

**Common errors & fixes**
- `ModuleNotFoundError: No module named 'langchain_core'`:
  - Ensure you're running with the activated venv where `pip install -r requirements.txt` ran.
  - Confirm interpreter: `which python3` and `python3 -m pip show langchain-core`.

- spaCy error `Expected a string, Doc, or bytes` or `Doc object is not callable`:
  - Ensure the spaCy model is installed (`en_core_web_trf`) and that `tools.py` uses `nlp(text)` once then iterates `doc.ents`.

- LLM function-call / structured output errors (400 tool_use_failed):
  - The aggregation node sends combined entity lists to the structured-output LLM; ensure entities are JSON-serializable and that `state` keys (`llm_entities`, `spacy_entities`, `gazetteer_entities`) exist even on errors.
  - Set `GROQ_API_KEY` and check model compatibility.

**Usage example (programmatic)**
```python
from code.run_graph import run_entity_extraction
text = open('Data/publication_example2.md').read()
entities = run_entity_extraction(text, ['algorithm','dataset','task'])
print(entities)
```

**Contributing**
- Open issues or PRs for bugfixes and improvements.
- Keep changes focused and add tests for extraction components where feasible.

