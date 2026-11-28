"""All settings in one place, read from environment variables / .env."""
import os

from dotenv import load_dotenv

load_dotenv()

# Database. Defaults fit running on the Mac; inside Docker use DB_HOST=db, DB_PORT=5432.
DB_URL = (
    f"postgresql://{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
    f"@{os.getenv('DB_HOST', 'localhost')}:{os.getenv('DB_PORT', '5434')}"
    f"/{os.environ['POSTGRES_DB']}"
)

# Which embedding model search and /ask use: bge-m3 | e5-large | nomic.
# The default is NOT a recommendation; the evaluation decides.
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")

# Local LLMs through Ollama (running natively on the Mac, not in Docker).
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:14b")
ALLOWED_LLMS = ("qwen3:14b", "gemma4:12b")

TOP_K = int(os.getenv("TOP_K", "5"))
