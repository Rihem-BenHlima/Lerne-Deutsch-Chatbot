from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / "backend" / ".env", extra="ignore")

    llm_model: str = "qwen3:4b-instruct"
    ollama_host: str = "http://localhost:11434"
    max_cefr_level: str = "B1"      # tutor supports CEFR A1 through B1

    temperature: float = 0.1
    num_ctx: int = 1536           # smaller KV cache fits more of the 4B model in 4 GB VRAM
    num_predict: int = 128        # hard cap on answer length; ~6 s at the measured ~20 tokens/s
    keep_alive: str = "30m"
    llm_timeout: float = 120.0    # longest silence tolerated: model loading + reading the prompt, or between tokens
    llm_max_seconds: float = 180.0  # longest a whole answer may take

    num_thread: int = 0           # CPU threads for the model; 0 = Ollama decides. Try your physical core count
    adaptive: bool = True         # measure this machine's speed and shrink context / answer length to hit the targets below
    first_word_target: float = 4.0    # seconds the student should wait for the first word, at most
    answer_target: float = 8.0        # seconds a whole answer should take, at most
    min_context_chars: int = 1000     # adaptive floor for course material
    min_answer_tokens: int = 64       # adaptive floor for answer length
    cors_origins: str = ""          # comma-separated browser origins allowed to call the API; empty = same-origin only
    rate_limit_requests: int = 12   # questions one client may ask per window; 0 = no limit
    rate_limit_window: float = 60.0 # window in seconds
    trust_proxy: bool = False       # True only behind your own reverse proxy: use X-Forwarded-For as the client address
    max_concurrent: int = 1       # answers generated at the same time; more just makes every one slower on a CPU

    context_chars: int = 1800     # course material sent per question; ~280 prompt tokens per 1,000 chars
    max_passages: int = 3

    vector_search: bool = True      # hybrid keyword + vector retrieval; False = keyword search only
    embed_backend: str = "ollama"   # local (TF-IDF + SVD, no download) | ollama (real embedding model)
    embed_model: str = "bge-m3"
    embed_timeout: float = 5.0      # seconds to wait for one question's embedding before falling back
    local_vector_fallback: bool = True   # fall back to local TF-IDF/LSA cosine search if Ollama embedder is unreachable
    query_with_local_vectors: bool = True  # live questions use the local index so bge-m3 is not loaded beside the chat model
    vector_k: int = 20              # candidates taken from the vector database
    vector_weight: float = 0.7      # weight of the vector ranking next to keyword search (1.0 = equal)
    cosine_min_similarity: float = 0.20      # demote/filter Ollama vector hits below this cosine score
    local_cosine_min_similarity: float = 0.12 # demote/filter local LSA/TF-IDF hits below this cosine score
    rrf_k: int = 60                 # reciprocal-rank-fusion constant

    knowledge_base_dir: Path = ROOT / "knowledge_base"
    processed_dir: Path = ROOT / "storage" / "processed"
    index_path: Path = ROOT / "storage" / "index.db"
    vector_dir: Path = ROOT / "storage" / "vectors"
    chats_db_path: Path = ROOT / "storage" / "chats.db"
    memory_max_chars: int = 500
    intent_data_dir: Path = ROOT / "data" / "intent_classifier"


settings = Settings()
