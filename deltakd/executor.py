"""Execute only the verified single-day, one-update calendar grammar."""

import re
from dataclasses import dataclass


def _minutes(value):
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
        raise ValueError("Expected 24-hour time")
    return int(value[:2]) * 60 + int(value[3:])


def _one(pattern, text):
    matches = re.findall(pattern, text)
    if len(matches) != 1:
        raise ValueError(f"Expected one match for {pattern}")
    return matches[0]


@dataclass(frozen=True)
class Calendar:
    policy: str
    meeting: int
    review: int
    requested: int
    room: str
    question: str
    choices: tuple[str, str]

    def answer(self, linked: bool):
        if type(linked) is not bool:
            raise ValueError("Expected a dependency decision")
        new_review = self.review + (self.requested - self.meeting if linked else 0)
        if not 0 <= new_review < 1440:
            raise ValueError("Day boundaries are unsupported")
        if self.question == "room":
            value = self.room
        else:
            minutes = self.requested if self.question == "meeting time" else new_review
            value = f"{minutes//60:02d}:{minutes%60:02d}"
        if self.choices.count(value) != 1:
            raise ValueError("The computed answer must occur exactly once")
        return "AB"[self.choices.index(value)]


def parse(text):
    facts, first, second, question, a, b, cue = text.splitlines()
    if (not a.startswith("A) ") or not b.startswith("B) ") or a[3:] == b[3:]
            or cue != "Which is correct? Answer A or B only."):
        raise ValueError("Unsupported answer format")
    rule, = [s for s in (first, second) if "minutes" in s]
    request, = [s for s in (first, second) if s != rule]
    times = re.findall(r"\b\d\d:\d\d\b", request)
    meeting = _minutes(_one(r"\bMeeting at (\d\d:\d\d)\b", facts))
    review = _minutes(_one(r"\bReview at (\d\d:\d\d)\b", facts))
    if len(times) not in (1, 2) or (len(times) == 2 and _minutes(times[0]) != meeting):
        raise ValueError("Expected one final time or a change from the original time")
    if meeting - review != int(_one(r"\b([0-9]+) minutes\b", rule)):
        raise ValueError("Conflicting time interval")
    field = _one(r"^What is the final (review time|meeting time|room)\?$", question)
    return Calendar(rule, meeting, review, _minutes(times[-1]), _one(r"\bRoom (\w+)", facts),
                    field, (a[3:], b[3:]))
