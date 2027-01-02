import os
import sys
sys.path.insert(0, '.')
from app.infrastructure.vector_db import QdrantAdapter

db = QdrantAdapter(
    url=os.environ['QDRANT_URL'],
    api_key=os.environ.get('QDRANT_API_KEY', '')
)

docs = db.scroll_by_drug_sections(
    drug_name='albuterol',
    canonical_sections=['dosage_and_administration', 'drug_interactions', 'indications', 'contraindications', 'warnings'],
    limit_per_section=2
)
print(f'Top-up returned {len(docs)} docs')
for d in docs:
    sec = d.metadata.get('canonical_section', 'unknown')
    print(f'  section={sec} score={d.score} content_len={len(d.content)}')
