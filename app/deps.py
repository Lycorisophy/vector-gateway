from app.config import get_settings
from app.core.chunker import Chunker
from app.core.embedder import Embedder
from app.db.es_client import ElasticsearchClient
from app.db.milvus_client import MilvusClient

settings = get_settings()
chunker = Chunker()
embedder = Embedder()
milvus_client = MilvusClient(settings)
es_client = ElasticsearchClient(settings)
