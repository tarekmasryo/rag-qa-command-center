# Artifact Manifest

This manifest records the packaged CSV artifacts used by the self-contained RAG QA Command Center release.

| file | rows | columns | sha256 |
|---|---:|---:|---|
| `data/eval_runs.csv` | 3824 | 49 | `9572a66063d83a1c58538018bdaab1a8c5490c0bc1fdc653987b7c583c62d7e1` |
| `data/rag_corpus_chunks.csv` | 5237 | 6 | `0d28cc6fdcd17ddafb174f88ca069c881272ec8f0200cf19cd2b2117a48f3dd8` |
| `data/rag_corpus_documents.csv` | 658 | 19 | `447082972c6cb37e1a7b8e5aa393f783fdfdd62e5f261522d73ba8a58adef565` |
| `data/rag_retrieval_events.csv` | 93375 | 12 | `cb8c26d659ab6f66b9e46c4fae57f759b0d3458e9261c675d420a35bf0641837` |
| `data/scenarios.csv` | 62 | 13 | `bab7549c4e1bf7670ab343defafe56178c99c3f24eb55661a6a66ef87cb36dc6` |
| `docs/data_dictionary.csv` | 99 | 5 | `3fc72a62f7e7ea22f4ddcc27a46b993c069db32842a98087fd3aa9079011ed8b` |

## Runtime contract

- The application loads these artifacts locally; no network call is required for first run.
- `load_bundle()` validates required columns, non-empty tables, primary keys, referential integrity, and basic metric ranges before rendering the UI.
- The data is synthetic/offline evaluation data. It is suitable for reproducible review workflows, not for production incident monitoring.
