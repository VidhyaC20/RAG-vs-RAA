import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# OpenAI Configuration


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

LLM_MODEL = os.getenv(
    "MODEL",
    "gpt-5-mini"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small"
)

TEMPERATURE = 0


# Paths


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

VECTOR_DB = os.path.join(BASE_DIR, "faiss_index")


# Document Processing


CHUNK_SIZE = 800

CHUNK_OVERLAP = 100

TOP_K = 3


# Metrics (Approximate GPT-5 Pricing)
# Update these values if pricing changes.


INPUT_COST_PER_1K = 0.00125

OUTPUT_COST_PER_1K = 0.01000


# Agent Configuration


MAX_TOOL_CALLS = 3

ENABLE_REASONING = True


# Supported Hospital Documents


PDF_FILES = [
    "Hospital_Policy.pdf",
    "Doctor_Schedule.pdf",
    "Insurance_Policy.pdf"
]