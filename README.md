# Car manual warning assistant

[![tests](https://github.com/Sammyjoseph999/car-manual-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/Sammyjoseph999/car-manual-rag/actions/workflows/tests.yml)

A driver sees a warning on the dashboard and asks what it means. This project builds an assistant that finds the right entry in the car's manual, says what to do, and says how urgent it is.

It starts from the standard retrieval-augmented generation (RAG) prototype, where the manual is cut into fixed-size chunks and a language model answers from the closest ones, and shows that using the manual's own structure works better and is safer.

The project began as a DataCamp guided project on RAG with LangChain. The structured approach, evaluation, urgency rule and tests here are my own extension of it.

## The idea

The manual pages are a lookup table: 32 warning messages, each with a procedure. So the assistant:

1. **Parses the table** into one record per warning, in place of arbitrary chunks.
2. **Retrieves the record** closest to the driver's question with a sentence-embedding model.
3. **Quotes the manual's procedure** for that record. No language model writes the answer, so it cannot contain an instruction the manual does not give.
4. **Reports urgency** ("stop now" or "service soon") with a keyword rule on the manual's wording.
5. **Admits doubt.** A low best score means "not found"; a runner-up almost as close as the best match is flagged as a close call, with the alternatives listed.

## Results

Share of questions where the right entry is ranked first (hit@1) or in the top three (hit@3):

| Questions | Metric | Fixed-size chunks | One record per warning | Records + abbreviations spelled out |
|---|---|---|---|---|
| Exact warning name (32) | hit@1 | 75% | 97% | 97% |
| | hit@3 | 97% | 100% | 100% |
| Driver's own words (12) | hit@1 | 83% | 92% | 92% |
| | hit@3 | 100% | 92% | 100% |

- Records put the right entry first for 31 of 32 exact-name questions, against 24 of 32 for chunks. A retrieved chunk also holds four to seven unrelated warnings; a retrieved record is the whole answer.
- The one driver question that fails is "The steering has suddenly become very heavy". The entry is called "EPS Assistance Failure" and never uses the word "steering". Spelling out dashboard abbreviations in the indexed text brings it into the top three.
- Across all 44 questions the assistant's top answer was wrong twice, and the close-call flag caught both. It also flagged two correct answers.
- 15 of the 32 warnings tell the driver to stop or act immediately.

The test is small, the driver questions were written with a language model's help, and the two thresholds were chosen by looking at these results. The notebook discusses these limits.

## Running it

The manual page is not included in this repository, because it is the manufacturer's text. It is the `mg-zs-warning-messages.html` file distributed with DataCamp's "Building RAG Chatbots for Technical Documentation" project. Save it as `data/mg-zs-warning-messages.html`, then:

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

No API key is needed. The embedding model (about 90 MB) is downloaded on first use.

From Python:

```python
from pathlib import Path

from carmanual.assistant import WarningAssistant
from carmanual.parse import parse_warnings
from carmanual.retrieve import load_embedder

records = parse_warnings(Path("data/mg-zs-warning-messages.html").read_text(encoding="utf-8"))
assistant = WarningAssistant(load_embedder(), records)

result = assistant.ask("My engine is running much too hot, what should I do?")
print(result["urgency"], "-", result["answer"])
```

To shorten answers for text-to-speech, pass any function that takes and returns a string as `rephraser=`. The match and the urgency level are decided before it runs.

## Tests

```bash
pip install -r requirements-test.txt
pytest
```

The 14 tests run on a small made-up manual with a stand-in embedder, so they need no data file, network access or model download.

## Layout

| File | Purpose |
|---|---|
| `carmanual/parse.py` | Reads the warning tables; also produces the fixed-size-chunk baseline |
| `carmanual/retrieve.py` | Embedding search and abbreviation expansion |
| `carmanual/urgency.py` | Keyword rule for how quickly to act |
| `carmanual/assistant.py` | Lookup, quoting, "not found" and close-call handling |
| `carmanual/evaluate.py` | The two question sets and the comparison |
| `notebook.ipynb` | Walk-through with results |

## License

The code is released under the [MIT License](LICENSE). Datasets keep the terms of their original sources, described above.
