import multiprocessing
from utils import load_config
from paths import CONFIG_YAML_FILE, GAZETTE_ENTITIES_FILE
from typing import List, Optional, Dict
from langchain_core.language_models import BaseChatModel
from prompt_builder import build_prompt_body
from llm import get_llm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from state_and_types import Entities
import re
import spacy
available_cpus = multiprocessing.cpu_count()
max_allowed_workers = max(1, available_cpus - 2)
print(f"Using a maximum of {max_allowed_workers} for parallel processing")

EXCLUDE_SPACE_ENTITY = {"DATE","CARDINAL"}
prompt_config = load_config(CONFIG_YAML_FILE)['entity_extraction']


def extract_entities_from_chunk(
        text:str,
        entity_type:Optional[List[str]],
        llm:BaseChatModel
) -> List[Dict[str,str]]:
    """
    Extract entities from the input text chunk

    Args:
    text: Input to extract entities from
    entity_type: List of entity types to extract (e.g ["algorithm","dataset","tool"])
    llm:The language model to use for extraction

    Returns:
    a list of extracted entities each represented as a dictionary

    """
    all_entities = []

    entity_types_with_none_of_the_above = entity_type + ["None of the above"]
    input_data =f"<text>\n{text}</text>\n<entity_types>\n {entity_types_with_none_of_the_above}</entity_types>\n"
    prompt = build_prompt_body(prompt_config,input_data=input_data)
    response = llm.with_structured_output(Entities).invoke(prompt).model_dump()

    all_entities.extend(
        [ i for i in response['entities'] if i['type'] != 'None of the above']
    )
    for entity in all_entities:
        entity['name'] = entity['name'].lower()

    return all_entities

def extract_entities_llm(
        text:str,
        entity_types: List[str],
        model_name: str = 'llama-3.3-70b-versatile',
        chunk_size : int = 4024,
        chunk_overlap : int = 256,
        entity_batch_size:  int = 10,
        parallelize: bool = False,
        max_workers: int = max_allowed_workers
) -> List[Dict[str,str]]:
    """
    Extract entities from the input text using recursive character

    Args:
    text: the input text to analyze
    entity_types: List of entity types to extract
    model_name: Name of llm model to use
    chunk_size: maximum size of each text chunk
    chunk_overlap: Number of characters to overlap between chunks
    entity_batch_size: Number of entity types to process in each batch
    parallelize: Whether to parallelize extraction using ThreadPoolExecutor
    max_workers: number of workers to use for parallelization

    Returns:
    List of extracted entities, each represented as a dictionary

    """

    llm = get_llm(model_name=model_name)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap = chunk_overlap,
        length_function = len
    )
    chunks = text_splitter.split_text(
        text
    )
    results = []

    def process_chunk_batch(chunk, batch_types):
        return extract_entities_from_chunk(chunk, batch_types,llm)
    
    if parallelize:
        futures = []
        with ThreadPoolExecutor(max_workers=max_workers) as executors:
          for chunk in chunks:
              for i in range(0,len(entity_types), entity_batch_size):
                  batch_types = entity_types[i : i + entity_batch_size]
                  futures.append(
                      executors.submit(process_chunk_batch,chunk, batch_types)
                  )
          for future in tqdm(
               as_completed(futures),
               total = len(futures),
               desc="LLM Extraction"
          ):
              try:
                  results.extend(future.result())
              except Exception as e:
                  print(f"Error in extracting task : {e}")
    else:
        for chunk in tqdm(chunks, desc="LLM Extraction"):
            for i in range(0, len(entity_types), entity_batch_size):
                batch_types = entity_types[i : i + entity_batch_size]
                results.extend(process_chunk_batch(chunk, batch_types))
    for entity in results:
        entity['method'] = 'llm'

    return results

nlp = spacy.load("en_core_web_trf")
def extract_entity_spacy(
        text: str, 
) -> List[Dict[str,str]]:
    """
    Extract unique named entities from the text using spaCy's transformer model

    Args:
        text: the input text to analyze for entities

    Returns:
        List of deduplicated extracted entities, each represented as a dictionary
        
    """
    seen = set()
    results = []
    
    model = nlp(text)

    for ent in model.ents:
        if ent.label_ in EXCLUDE_SPACE_ENTITY:
            continue
        key = (ent.text.lower(),ent.label_)
        if key not in seen:
            seen.add(key)
            results.append(
                {
                    "name":ent.text.lower(),
                    "type":ent.label_,
                    "method":"encoder"
                }
            )
    return results


def extract_entities_gazetteer(text: str) -> List[Dict[str,str]]:
    """
    Extracts unique entities from the text based on a predefined list (gazetteer).
    Pure regex-based extraction. Deduplicates results based on entity name and type

    Args:
        text: the input text string

    Returns:
        A list of unique extracted entities, each represented as a dictionary
    """

    entities = load_config(GAZETTE_ENTITIES_FILE)
    if not text:
        return []
    seen = set()
    deduped_entites = []

    for entity_name, entity_type in entities.items():
        pattern = r"\b" + re.escape(entity_name) + r"\b"
        
        try:
            for _ in re.finditer(pattern,text, re.IGNORECASE):
                key = (entity_name.lower(),entity_type)
                if key not in seen:
                    seen.add(key)
                    deduped_entites.append({
                        "name":entity_name.lower(),
                        "type":entity_type,
                        "method":"gazetteer"
                    })
        except re.error as e:
            print(f"Regex error for entity '{entity_name}: {e}")
            continue
    return deduped_entites

