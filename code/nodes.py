from typing import Dict, Any
from tools import (
    extract_entities_llm,
      extract_entities_gazetteer, 
      extract_entity_spacy
)
from state_and_types import EntityExtractionState, Entities
from utils import load_config
from paths import CONFIG_YAML_FILE
from llm import get_llm
import json

config = load_config(CONFIG_YAML_FILE)
MAX_ENTITIES = config.get("max_entites", 5)

def llm_extraction_node(state:EntityExtractionState) -> Dict[str,Any]:
 """Node that performs llm based extraction"""
 print("Running LLM based entity extraction...")
 try:
   entities = extract_entities_llm(
     text = state['text'],
     entity_types = state['entity_types'],
     model_name = 'llama-3.3-70b-versatile',
     parallelize=True
   )
   print(f"LLM Extraction completed: {len(entities)} entities found")
   print("LLM entities")
   for i, result in enumerate(entities, 1):
     print(f"{i:2d} {result['name']:25} | {result['type']:15}")
   print("_" * 80)
   return{"llm_entities":entities}
 except Exception as e:
   print(f"LLM extraction failed: {e}")
   return {"llm_entities":[]}

def spacy_extraction_node(state:EntityExtractionState) -> Dict[str,Any]:
    """Node that performs spaCy based extraction"""
    print("Running spaCy based extraction...")
    try:
      results = extract_entity_spacy(text=state['text'])
      print(f"Spacy extraction completed: {len(results)} entitites")
      print("Spacy results")
      for i, result in enumerate(results, 1):
        print(f"{i:2d} {result['name']:25} | {result['type']:15}")
      print("_" * 80)
      return{"spacy_entities":results}
    except Exception as e:
     print(f"Spacy extraction failed: {e}")
     return {"spacy_entities":[]}


def gazetteer_extraction_node(state:EntityExtractionState) -> Dict[str,Any]:
    """Node that performs Gazetteer based extraction"""
    print("Running Gazetteer based extraction...")
    try:
      results = extract_entities_gazetteer(text=state['text'])
      print(f"Gazetteer extraction completed: {len(results)} entitites")
      print("Gazetteer results")
      for i, result in enumerate(results, 1):
        print(f"{i:2d} {result['name']:25} | {result['type']:15}")
      print("_" * 80)
      return{"gazetteer_entities":results}
    except Exception as e:
     print(f"Gazetteer extraction failed: {e}")
     return {"gazetteer_entities":[]}



def aggregation_node(state:EntityExtractionState) -> Dict[str,Any]:
    """Node that aggregates entities from all three extractions"""
    print("Aggregating entities from all three extractions...")

    llm = get_llm(model_name='llama-3.3-70b-versatile').with_structured_output(Entities)

    combined = []
    combined.extend(state.get('llm_entities', []) or [])
    combined.extend(state.get('spacy_entities', []) or [])
    combined.extend(state.get('gazetteer_entities', []) or [])

    entities_json = json.dumps(combined, ensure_ascii=False)

    prompt = f"""
        Extract the most important entities from the list of entities.
        Your response should not contain more than {MAX_ENTITIES} entities.
        Return a JSON object matching the `Entities` schema (field `entities` is a list).

        Entities:
        {entities_json}
    """

    response = llm.invoke(prompt).model_dump()

    return{'entities':response['entities']}