# Screenplay RAG

A learning-focused screenplay RAG project showcase built around scene-aware retrieval, reranking, role-specific prompts, local generation, and citation grounding.

## Architecture

```text
screenplay
    -> scene-aware ingestion
    -> TF-IDF, hybrid, Ollama semantic, or Chroma candidate retrieval
    -> optional TF-IDF reranking
    -> role-specific system/user prompt
    -> custom or LangChain Ollama answer
    -> citation grounding and abstention
```

## Current Status

- Scene-aware screenplay parser
- Heading-aware text prepared for embeddings
- TF-IDF and cosine-similarity retrieval
- Ollama semantic retrieval with `granite-embedding:278m`
- Hybrid TF-IDF and semantic score fusion
- Optional TF-IDF reranking over retrieved candidates
- Persistent Chroma retrieval
- Multi-screenplay `.txt` and text-based `.pdf` ingestion with stable screenplay IDs
- Screenplay-scoped querying and screenplay-qualified citations
- Repeatable Chroma index updates with stale-scene pruning
- Assistant Director, Producer, and Cinematographer roles
- Grounded prompts with screenplay evidence
- Citation validation and grounded abstention
- Custom and parallel LangChain Ollama answer providers
- Pytest test suite
- 30-case, ten-screenplay retrieval evaluation with Recall@k, MRR, and screenplay Hit@1

## Quick Demo

Start with the default TF-IDF retriever and custom Ollama provider:

```bash
export OLLAMA_MODEL=granite4.2:3b
screenplay-rag --role producer
```

Run the completed two-stage hybrid retrieval and reranking path:

```bash
screenplay-rag --role producer --retriever hybrid --reranker tfidf --candidate-count 10
```

Ask questions across the supplied screenplay corpus, or limit questions to a
single filename-derived screenplay ID:

```bash
screenplay-rag --role producer --scripts data/screenplays --retriever tfidf
screenplay-rag --role producer --scripts data/screenplays --screenplay inception-2010
```

The reranker reduces broader candidate scenes to the final `top_k` evidence used in the prompt. Answers cite retrieved scenes and abstain when evidence or citations are insufficient.

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project and its development dependencies in editable mode:

```bash
python -m pip install -e ".[dev]"
```

Run the tests:

```bash
python -m pytest
```

## Usage

Set the Ollama model and run the role-based assistant:

```bash
export OLLAMA_MODEL=granite4.2:3b
screenplay-rag --role assistant_director
```

`--scripts` accepts one `.txt` or text-based `.pdf` file, or a directory of
those files. Multiple files can be passed as separate values. IDs are derived
from each filename stem in lowercase, with underscores normalized to hyphens;
use that ID with `--screenplay` to restrict the conversation. The default
remains `data/script.txt` for backwards compatibility.

Build or update the persistent Chroma index for a screenplay collection before
using `--retriever chroma`:

```bash
python scripts/build_chroma_index.py --scripts data/screenplays
screenplay-rag --role producer --scripts data/screenplays --retriever chroma
```

Indexing uses stable `screenplay-id:scene-number` IDs, upserts current scenes,
then removes obsolete scenes for only the screenplay files being indexed.
Chroma queries are filtered to the screenplay IDs loaded by the current
assistant invocation, so other indexed collections do not enter the answer.

The assistant defaults to the custom Ollama provider and the TF-IDF baseline.
The custom provider waits up to 10 minutes for a response by default; set
`OLLAMA_TIMEOUT` to change the timeout in seconds.
Choose alternate pipeline components explicitly when comparing implementations:

```bash
screenplay-rag --role producer --retriever semantic --provider langchain
screenplay-rag --role cinematographer --retriever chroma --provider custom
screenplay-rag --role assistant_director --retriever hybrid --provider langchain
screenplay-rag --role producer --retriever hybrid --reranker tfidf --candidate-count 10
```

The assistant can also be started with `python -m screenplay_rag`.

Available retrievers are `tfidf`, `semantic`, `chroma`, and `hybrid`. Available
providers are `custom` and `langchain`. Reranking is optional and is enabled with
`--reranker tfidf`; `--candidate-count` controls the broader retrieval set.
Build the Chroma index before selecting `--retriever chroma`. Hybrid retrieval
uses equal lexical and semantic weight by default; set `RAG_SEMANTIC_WEIGHT` to
a value from `0.0` to `1.0` to adjust it:

```bash
export RAG_SEMANTIC_WEIGHT=0.7
```

Available roles:

```bash
screenplay-rag --role assistant_director
screenplay-rag --role producer
screenplay-rag --role cinematographer
```

Run the deterministic TF-IDF retrieval evaluation over the supplied corpus:

```bash
python scripts/evaluate_retrieval.py
```

The 30 labeled cases in `evaluation/retrieval_cases.json` cover ten scripts,
with early, middle, and late scenes represented for each. The report separates
scene Recall@k and MRR from Screenplay Hit@1, and also groups metrics by scene
range. Change the cutoff or select additional retrievers explicitly:

```bash
python scripts/evaluate_retrieval.py --top-k 5 --retrievers tfidf
python scripts/evaluate_retrieval.py --top-k 5 --retrievers semantic hybrid hybrid-reranked
```

Ollama-backed semantic and hybrid retrieval require the configured local
embedding model. To include Chroma, build the index first:

```bash
python scripts/build_chroma_index.py --scripts data/screenplays
python scripts/evaluate_retrieval.py --retrievers chroma
```

## Retrieval Results

On the 30-question sample-corpus set with TF-IDF and `top_k=5`:

| Metric | Result |
| --- | ---: |
| Screenplay Hit@1 | 96.7% (29/30) |
| Scene Recall@5 | 66.7% (20/30) |
| Scene MRR | 0.434 |

Screenplay identification is strong on this curated set, but the expected scene
appears in the top five in only two-thirds of cases. The benchmark measures
retrieval, not answer correctness, citation quality, or answer-level abstention.
These are sample-corpus results, not evidence of general performance or proof
that RAG outperforms a capable model reading one selected screenplay directly.

A whole-corpus direct-context comparison is not reported: the extracted corpus
contains about 1.56 million characters across 2,603 scenes, exceeding the
131,072-token context window reported by the local `granite4.2:3b` model. A
future fair answer-level comparison needs a fixed context budget, curated answer
labels, and separate correctness and grounding scores.

## Input Limits

The tested inputs are the ten PDFs in `data/screenplays` plus UTF-8 `.txt`
screenplays. PDF text is extracted locally with `pypdf`; scanned/image-only
PDFs, OCR, Final Draft files, and screenplay layouts without recognizable
`INT.`/`EXT.` scene headings are not supported. The parser normalizes the
scene-number prefixes present in some supplied PDFs, but it is a lightweight
scene splitter rather than a universal screenplay-format parser.

## Screenplay Copyright

`data/script.txt` is an original screenplay owned by the project author. The screenplay is included for this project and is not offered under an open-source license. It may not be reproduced, redistributed, or reused without permission from the author.

## Future Extensions

- Add answer-level evaluation against a fixed context budget, including citation support and abstention quality
- Expand format support and add OCR for scanned scripts
- Compare cross-encoder reranking with the current TF-IDF reranker
- Add workflow orchestration after the linear RAG pipeline is measured
- Evaluate whether screened-source or API ingestion improves retrieval
