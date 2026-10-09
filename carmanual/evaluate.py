"""Compare retrieval over fixed-size chunks with retrieval over one record per warning."""
from .retrieve import Index, warning_text

# What a driver might actually say, paired with the warning it should lead to.
DRIVER_QUESTIONS = [
    ("My engine is running much too hot, what should I do?", "Engine Coolant Temperature High"),
    ("The oil pressure light has come on.", "Low Oil Pressure"),
    ("Something is wrong with the brakes.", "Brake Fault"),
    ("The airbag light is on.", "Airbag Fault"),
    ("The tyre pressure monitoring system is not working.", "TPMS Fault"),
    ("The battery does not seem to be charging.", "12V Battery Charging System Fault"),
    ("Cruise control has stopped working.", "Cruise Control Fault"),
    ("The steering has suddenly become very heavy.", "EPS Assistance Failure"),
    ("The handbrake is not holding the car on a slope.", "Park Brake Force Not Enough"),
    ("The fuel gauge reading looks wrong.", "Fuel Sensor Fault"),
    ("The particulate filter is clogged.", "Gasoline Particular Filter Full"),
    ("Hill descent control is not available.", "Hill Descent Control Fault"),
]


def exact_questions(records):
    """One question per warning, using the message exactly as the dashboard shows it."""
    return [(f"The {r['warning']} warning has appeared. What does this mean and what should I do?", r["warning"])
            for r in records]


def _rank(found):
    return next((i for i, hit in enumerate(found, start=1) if hit), None)


def evaluate(embedder, records, chunks, questions, ks=(1, 3), expand=True):
    """Hit rates for both indexes on the same questions.

    For the record index a hit is the right warning. For the chunk index a hit
    is a chunk that contains that warning's full entry (name and procedure),
    because a chunk with only half the entry cannot support a correct answer.
    """
    by_name = {r["warning"]: r for r in records}
    record_index = Index(embedder, [warning_text(r, expand=expand) for r in records])
    chunk_index = Index(embedder, chunks)
    top = max(ks)

    rows = []
    for question, expected in questions:
        target = by_name[expected]
        record_hits = [records[i]["warning"] == expected for i, _ in record_index.search(question, top)]
        chunk_hits = [target["warning"] in chunks[i] and target["procedure"] in chunks[i]
                      for i, _ in chunk_index.search(question, top)]
        rows.append({"question": question, "expected": expected,
                     "rank_records": _rank(record_hits), "rank_chunks": _rank(chunk_hits)})

    def rate(column, k):
        return sum(row[column] is not None and row[column] <= k for row in rows) / len(rows)

    summary = {f"hit@{k}": {"fixed-size chunks": rate("rank_chunks", k), "one record per warning": rate("rank_records", k)}
               for k in ks}
    return rows, summary


def split_entries(records, chunks):
    """Warnings whose entry is not contained whole in any single chunk."""
    return [r["warning"] for r in records
            if not any(r["warning"] in chunk and r["procedure"] in chunk for chunk in chunks)]
