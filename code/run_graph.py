from nodes import(
    llm_extraction_node,
    spacy_extraction_node,
    gazetteer_extraction_node,
    aggregation_node
)
import os
from langgraph.graph import StateGraph,START,END
from typing import Dict, List, Optional
from state_and_types import EntityExtractionState
from utils import load_publication,load_config
from paths import OUTPUT_DIR,CONFIG_YAML_FILE

config = load_config(CONFIG_YAML_FILE)
def create_entity_extraction_graph() -> StateGraph:
    #create the graph
    graph = StateGraph(EntityExtractionState)

    #add nodes
    graph.add_node('llm_extraction', llm_extraction_node)
    graph.add_node('spacy_extraction', spacy_extraction_node)
    graph.add_node('gazetteer_extraction', gazetteer_extraction_node)
    graph.add_node('aggregation', aggregation_node)


    #add edges
    #start node connects to all three extraction nodes in parallel
    graph.add_edge(START,'llm_extraction')
    graph.add_edge(START,'spacy_extraction')
    graph.add_edge(START,'gazetteer_extraction')

    #all extraction nodes feed to aggregation
    graph.add_edge('llm_extraction','aggregation')
    graph.add_edge('spacy_extraction','aggregation')
    graph.add_edge('gazetteer_extraction','aggregation')

    #aggregation leads to END
    graph.add_edge('aggregation',END)

    return graph.compile()


def run_entity_extraction(text,entity_types):
    graph = create_entity_extraction_graph()
    initial_state = {
        "text":text,
        "entity_types":entity_types,
        "entities":[],
        

    }
    final_state = graph.invoke(initial_state)
    return final_state['entities']

if __name__ == '__main__':
    sample_text = load_publication(2)
    print("=" * 80)
    print("🔍 MULTI-METHOD ENTITY EXTRACTION DEMO")
    print("=" * 80)
    
    results = run_entity_extraction(
        text = sample_text,
        entity_types = config['entity_extraction']['entity_types']
    )
    print("=" * 80)
    print("Final Extracted Entities")
    print("=" * 80)

    for i, entity in enumerate(results, 1):
        print(f"{i:2d} {entity['name']:25} | {entity['type']:15}")
    
    print(f"\nTotal unique entities extracted: {len(results)}")