"""The assistant: find the warning, quote the manual, say how urgent it is."""
from .retrieve import Index, warning_text
from .urgency import classify_urgency

NOT_FOUND = ("I could not find that warning in the manual. "
             "If a warning light is on and you are unsure, stop when it is safe and contact a repairer.")


class WarningAssistant:
    """Answers from one record per warning.

    The reply is assembled from the manual's own procedure text, so it cannot
    contain an instruction the manual does not give. An optional rephraser
    (any callable taking and returning a string) can shorten it for speech.
    """

    def __init__(self, embedder, records, min_score=0.35, min_margin=0.05, rephraser=None):
        self.records = records
        self.index = Index(embedder, [warning_text(record) for record in records])
        self.min_score = min_score
        self.min_margin = min_margin
        self.rephraser = rephraser

    def lookup(self, question, top_k=3):
        return [{**self.records[i], "score": score} for i, score in self.index.search(question, top_k)]

    def ask(self, question):
        matches = self.lookup(question)
        best = matches[0]
        if best["score"] < self.min_score:
            return {"question": question, "found": False, "answer": NOT_FOUND, "matches": matches}

        urgency = classify_urgency(best["procedure"])
        procedure = self.rephraser(best["procedure"]) if self.rephraser else best["procedure"]
        # When the runner-up is almost as close, say so: the driver can read the
        # exact message off the dashboard, and a wrong confident answer is worse.
        ambiguous = len(matches) > 1 and best["score"] - matches[1]["score"] < self.min_margin
        return {
            "question": question,
            "found": True,
            "warning": best["warning"],
            "urgency": urgency,
            "ambiguous": ambiguous,
            "alternatives": [m["warning"] for m in matches[1:]] if ambiguous else [],
            "answer": f"{best['warning']}: {procedure}",
            "matches": matches,
        }
