"""How quickly the driver has to act, read from the manual's own wording.

This is a keyword rule on purpose. Whether to tell someone to stop the car is
not a decision to leave to a language model's phrasing.
"""
import re

LEVELS = ("stop now", "service soon", "information")

STOP_PATTERNS = [
    r"\bstop the (vehicle|car)\b",
    r"\bswitch off the engine\b",
    r"\bimmediately\b",
    r"\bdo not drive\b",
]
SERVICE_PATTERNS = [
    r"\bas soon as possible\b",
    r"\bauthorised repairer\b",
    r"\bconsult\b",
    r"\bcontact\b",
    r"\bseek service\b",
]


def classify_urgency(procedure):
    text = procedure.lower()
    if any(re.search(pattern, text) for pattern in STOP_PATTERNS):
        return "stop now"
    if any(re.search(pattern, text) for pattern in SERVICE_PATTERNS):
        return "service soon"
    return "information"
