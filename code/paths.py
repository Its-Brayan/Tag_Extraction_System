import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR,"Data")
CONFIG_FILE_PATH = os.path.join(ROOT_DIR,'Config')
CONFIG_YAML_FILE = os.path.join(CONFIG_FILE_PATH,'config.yaml')
GAZETTE_ENTITIES_FILE = os.path.join(CONFIG_FILE_PATH,'gazette_entities.yaml')
REASONING_STRATEGIES_FILE=os.path.join(CONFIG_FILE_PATH,'reasoning_strategies.yaml')
OUTPUT_DIR = os.path.join(ROOT_DIR,'Outputs')