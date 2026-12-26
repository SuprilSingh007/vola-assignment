"""Does an answer only say what the results say? Plain code, no model.

Two checks:

    numbers    Every amount, percentage, date and count has to be in the results or the profile.
    extremes   An amount or month called "highest" or "lowest" has to be exactly that.

The model's own arithmetic doesn't pass, even when it is right, because we can't tell right from
wrong without knowing what it meant to calculate. It can use the `calculate` tool instead. The
one exception is "other categories: $902", which can only mean the total minus the groups listed.

A number that exists but is described wrongly ("$2,122 on food" when it was housing) gets through.
The extremes check covers the one kind of wrong description that we saw models make.
"""

import itertools
import re
import unicodedata
from calendar import monthrange
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from vola_pipeline.calculator import PERCENTAGES, CalculationResult
from vola_pipeline.charts import ROLLING_MONTHS, ChartResult
from vola_pipeline.operations import QueryResult
from vola_pipeline.periods import DateRange
from vola_pipeline.profile import UserProfile
from vola_pipeline.tools import ToolOutcome

type Month = tuple[int, int]
type Direction = Literal["highest", "lowest"]

TOLERANCE = 0.5 + 1e-9  # to the nearest dollar, and floats aren't exact
# Lengths of time that say nothing about the user's money ("the last 6 months").
USUAL_MONTH_COUNTS = {1, 2, 3, 6, 12}


@dataclass(frozen=True)
class Problem:
    kind: Literal["number", "extreme"]
    text: str  # the words in the answer


@dataclass(frozen=True)
class _Series:
    """The groups of one result, to look up what the highest and lowest are."""

    values: dict[str, float]
    by_month: bool
    # False when `top_n` cut off that end, because then we don't know.
    knows: dict[Direction, bool]

    def extreme(self, direction: Direction) -> float:
        return (max if direction == "highest" else min)(self.values.values())


@dataclass
class _Evidence:
    amounts: set[float] = field(default_factory=set)
    percents: set[float] = field(default_factory=set)
    # What is left of a total after its largest groups. Only for "other" and "the rest".
    rests: set[float] = field(default_factory=set)
    numbers: set[float] = field(default_factory=set)  # calculated, such as 3.8 months
    limits: set[float] = field(default_factory=set)  # "purchases over $500"
    asked: set[float] = field(default_factory=set)  # amounts in the question
    used: set[float] = field(default_factory=set)  # what went into a calculation
    charts: set[str] = field(default_factory=set)
    transaction_counts: set[float] = field(default_factory=set)
    days: set[date] = field(default_factory=set)
    months: set[Month] = field(default_factory=set)
    month_counts: set[float] = field(default_factory=lambda: {float(n) for n in USUAL_MONTH_COUNTS})
    longest_list: int = ROLLING_MONTHS
    names: set[str] = field(default_factory=set)
    series: list[_Series] = field(default_factory=list)


def find_problems(
    answer: str,
    outcomes: Iterable[ToolOutcome],
    *,
    profile: UserProfile,
    today: date,
    question: str = "",
) -> list[Problem]:
    """What `answer` says that the results don't. Empty when everything is grounded.

    Dates may also come from the `question` ("I have nothing for March 2024"). Its amounts may only
    be repeated as the user's own ("a $500 trip", "not $9,999"), or the model could confirm an
    amount that the user made up.
    """
    dates, asked = _read_dates(_clean(question))
    amounts = {_amount(match) for match in AMOUNT.finditer(asked)}
    evidence = _collect(outcomes, profile, today, amounts)
    # "10 months", "5 years". Not larger ones, which could be amounts without a dollar sign.
    evidence.numbers |= {_value(each) for each in PLAIN.findall(asked) if _value(each) <= 366}
    for claim in dates:
        evidence.months |= {(year, claim.month) for year in _years(claim, evidence)}
        if claim.day and claim.year:
            evidence.days |= set(_as_date(claim.year, claim.month, claim.day))
    text = _clean(answer)
    for name in sorted(evidence.names, key=len, reverse=True):  # "Microsoft 365" is not a number
        text = re.sub(re.escape(_clean(name)), _blank, text, flags=re.IGNORECASE)
    found = [
        *(Problem("number", each) for each in _ungrounded(text, evidence)),
        *(Problem("extreme", each) for each in _wrong_extremes(text, evidence.series)),
    ]
    return list(dict.fromkeys(found))


# What the results say


def _collect(
    outcomes: Iterable[ToolOutcome], profile: UserProfile, today: date, asked: set[float]
) -> _Evidence:
    evidence = _Evidence(asked=asked)
    evidence.days |= {today, profile.first_transaction, profile.last_transaction}
    evidence.transaction_counts.add(profile.transaction_count)
    evidence.amounts |= {row.value for row in profile.top_categories}
    if profile.average_monthly_spending is not None:
        evidence.amounts.add(profile.average_monthly_spending)
    # "I can't predict January": the month after today is where forecasts are about.
    evidence.months.add((today.year + today.month // 12, today.month % 12 + 1))

    for outcome in outcomes:
        if isinstance(outcome.result, ChartResult):
            if outcome.result.path:
                evidence.charts.add(outcome.result.path)
            evidence.amounts |= set(outcome.result.derived.values())
            for result in outcome.result.data.values():
                _add(evidence, result)
        elif isinstance(outcome.result, CalculationResult):
            _add_calculation(evidence, outcome.result)
        elif outcome.result is not None:
            _add(evidence, outcome.result)
    evidence.months |= {(day.year, day.month) for day in evidence.days}
    return evidence


def _add_calculation(evidence: _Evidence, result: CalculationResult) -> None:
    if result.operation in PERCENTAGES:
        evidence.percents.add(result.value)
        return
    if result.operation == "percent_of":
        evidence.percents |= {each.value for each in result.inputs}
    evidence.used |= {each.value for each in result.inputs}
    # A calculation can't turn the user's own amount into a fact ("you spent $9,999").
    if not _near(result.value, evidence.asked):
        evidence.amounts.add(result.value)
    evidence.numbers.add(result.value)
    if result.rounded_up is not None:
        evidence.numbers.add(result.rounded_up)
    if result.value.is_integer():
        evidence.transaction_counts.add(result.value)


def _add(evidence: _Evidence, result: QueryResult) -> None:
    query = result.query
    if query.min_amount is not None:
        evidence.limits |= {query.min_amount, query.min_amount - 1}
    if query.max_amount is not None:
        evidence.limits |= {query.max_amount, query.max_amount + 1}
    for period in (result.requested, result.covered):
        if period is not None:
            evidence.days |= {period.start, period.end}
            evidence.months |= set(_months_in(period))
    if result.empty is not None and result.empty.suggested_period:
        year, month = result.empty.suggested_period.split("-")
        evidence.months.add((int(year), int(month)))

    evidence.transaction_counts.add(result.transaction_count)
    evidence.month_counts.add(result.months_covered)
    evidence.numbers.add(result.days_covered)
    evidence.longest_list = max(
        evidence.longest_list,
        result.months_covered,
        len(result.rows) + result.groups_left_out,
        query.top_n or 0,
    )
    values = evidence.transaction_counts if query.aggregate == "count" else evidence.amounts
    values |= {row.value for row in result.rows}
    if result.overall is not None:
        values.add(result.overall)
        if query.aggregate == "total" and query.group_by not in (None, "month"):
            sums = itertools.accumulate(sorted((row.value for row in result.rows), reverse=True))
            evidence.rests |= {result.overall - each for each in sums}
    if result.monthly_average is not None:
        values.add(result.monthly_average)
    values |= {
        row.change_from_previous_month
        for row in result.rows
        if row.change_from_previous_month is not None
    }
    evidence.percents |= {row.share_percent for row in result.rows if row.share_percent is not None}

    if result.percent_of_income is not None:
        evidence.percents.add(result.percent_of_income)

    evidence.names |= set(result.matched_merchants or [])
    if query.group_by == "merchant":
        evidence.names |= {row.group for row in result.rows}
    if query.group_by == "transaction":  # "2025-05-26 Target Refund"
        # "Here are the 20 largest transactions. The other 91 are left out."
        evidence.transaction_counts |= {len(result.rows), result.groups_left_out}
        for row in result.rows:
            day, _, name = row.group.partition(" ")
            evidence.days.add(date.fromisoformat(day))
            evidence.names.add(name)
    if len(result.rows) > 1:
        complete = result.groups_left_out == 0
        smallest_first = query.sort == "smallest_first"
        largest_first = query.sort in (None, "largest_first") and query.group_by != "month"
        evidence.series.append(
            _Series(
                # Numbered, because two transactions can have the same label.
                values={
                    row.group if query.group_by == "month" else f"{number} {row.group}": row.value
                    for number, row in enumerate(result.rows)
                },
                by_month=query.group_by == "month",
                knows={
                    "highest": complete or largest_first,
                    "lowest": complete or smallest_first,
                },
            )
        )


def _months_in(period: DateRange) -> Iterator[Month]:
    first, last = period.start, period.end
    for number in range(first.year * 12 + first.month - 1, last.year * 12 + last.month):
        yield number // 12, number % 12 + 1


# What the answer says

NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
_ORDINAL = r"(?:st|nd|rd|th)?"
# Capital letters only for the names that are also ordinary words.
MONTH = (
    r"(?:(?i:jan(?:uary)?|feb(?:ruary)?|apr(?:il)?|june?|july?|aug(?:ust)?|sept?(?:ember)?"
    r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|Mar(?:ch)?|May(?! I\b))\b\.?"
)
MONTH_NAMES = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

ISO_DATE = re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{2})(?:-(?P<day>\d{2}))?\b(?!-?\d)")
SLASH_DATE = re.compile(r"\b(?P<month>\d{1,2})/(?P<day>\d{1,2})/(?P<year>\d{4})\b")
# Spaces instead of \s, so that a match never runs on into the next line of a list.
NAMED_DATE = re.compile(
    rf"(?:(?<![\d$.,])\b(?P<day_1>\d{{1,2}}){_ORDINAL}(?: *(?:-|to) *(?P<day_2>\d{{1,2}})"
    rf"{_ORDINAL})? +(?:of +)?)?"
    rf"\b(?P<month>{MONTH})"
    rf"(?: +(?P<day_3>\d{{1,2}}){_ORDINAL}(?![\d%]|[,.]\d)"
    rf"(?: *(?:-|to) *(?P<day_4>\d{{1,2}}){_ORDINAL}(?![\d%]|[,.]\d))?)?"
    rf"(?:(?:,? +| *, *)(?P<year>(?:19|20)\d{{2}})\b(?!,\d)| +'(?P<short_year>\d{{2}})\b)?"
)
YEAR = re.compile(r"(?<![\w.,$])(?:19|20)\d{2}(?![\w%]|[.,]\d)")

AMOUNT = re.compile(
    rf"[$€£]\s?-?(?P<before>{NUMBER})(?P<scale>\s?(?:k|m|bn|thousand|million|billion)\b)?"
    rf"|(?<![\w.,])(?P<after>{NUMBER})\s?(?:dollars?|usd|bucks)\b",
    re.IGNORECASE,
)
PERCENT = re.compile(rf"(?<![\w.,])({NUMBER})\s?(?:%|per\s?cent\b)", re.IGNORECASE)
ONE_TO_TWELVE = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
WORDS = {word: str(number) for number, word in enumerate(ONE_TO_TWELVE, start=1)}
COUNTED = r"(?:transactions?|purchases?|payments?|deposits?|refunds?|charges?|visits?|orders?)"
COUNT = re.compile(
    rf"(?<![\w.,])(?P<count>{NUMBER}) +(?:[a-z-]+ +){{0,2}}{COUNTED}\b", re.IGNORECASE
)
CHART_COUNT = re.compile(
    rf"(?<![\w.,])(?P<count>\d+|{'|'.join(ONE_TO_TWELVE)}) +(?:[a-z-]+ +)?charts\b", re.IGNORECASE
)
# The user's own amount: "a $500 trip", "well above $500", "not $9,999".
REPEATED = re.compile(
    r"(?:\b(?:an?|the|that|this|another|extra|at least|above|below|to save|reach)\s+"
    r"|(?:\bnot|n't|\brather than|\binstead of|\bgoal|\btarget)\b[^$]*)$",
    re.IGNORECASE,
)
# What the user said about the past stays unproven, also after a calculation with it.
FACT = re.compile(
    r"\b(?:spent|spend|paid|pay|earned|earn|received|made|cost|was|were|is|are|came to)\s+"
    r"(?:\w+\s+)?$",
    re.IGNORECASE,
)
LIMIT = re.compile(
    r"\b(?:over|above|under|below|at least|at most|up to|more than|less than)\s+$",
    re.IGNORECASE,
)
REST = re.compile(r"\b(?:other|others|rest|remaining|everything else)\b", re.IGNORECASE)
MONTH_COUNT = re.compile(r"(?<![\w.,])(\d+)[ -](?:[a-z]+ )?months?\b", re.IGNORECASE)
PLAIN = re.compile(rf"(?<![\w.,]){NUMBER}(?!\w)")
NOT_A_CLAIM = re.compile(
    r"^\s*(?:[-#>|]+\s*)*\d{1,2}[.)]\s"  # list numbers
    r"|\b\d+(?:st|nd|rd|th)\b|\bQ[1-4]\b",
    re.MULTILINE,
)
# Only in front of "purchases" and the like: "one of your goals" is not a count.
WORD_COUNT = re.compile(
    rf"\b({'|'.join(WORDS)})(?= +(?:(?!of\b)[a-z-]+ +){{0,2}}{COUNTED}\b)", re.IGNORECASE
)
AMOUNT_IN_WORDS = re.compile(
    rf"\b(?:{'|'.join(WORDS)}|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"[\s-](?:hundred|thousand|million)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _DateClaim:
    text: str
    month: int
    year: int | None = None
    day: int | None = None


def _clean(text: str) -> str:
    """Remove formatting that would get between a number and its meaning."""
    text = unicodedata.normalize("NFKC", text)  # also turns special spaces into plain ones
    text = re.sub(r"[*`]|(?<!\w)_+|_+(?!\w)", "", text)
    text = text.replace("\u2014", " - ")  # "December 2025\u201414.5% more" is not a date
    text = re.sub("[\u2010-\u2015\u2212]", "-", text)  # every other kind of dash and minus
    return text.replace("\u2019", "'")


def _blank(match: re.Match[str]) -> str:
    return " " * len(match[0])


def _value(number: str) -> float:
    return float(number.replace(",", ""))


def _amount(match: re.Match[str]) -> float:
    return _value(match["before"] or match["after"])


def _ungrounded(text: str, evidence: _Evidence) -> Iterator[str]:
    """Read the most specific kinds first, and blank out what has been read."""
    dates, text = _read_dates(text)
    for claim in dates:
        if not _is_known_date(claim, evidence):
            yield claim.text

    for match in AMOUNT.finditer(text):
        known = evidence.amounts
        lead = SENTENCE_END.split(text[: match.start()])[-1]
        if REST.search(lead):
            known = known | evidence.rests
        in_calculation = _near(_amount(match), evidence.used) and not FACT.search(lead)
        if REPEATED.search(lead) or in_calculation:
            known = known | evidence.asked
        if LIMIT.search(lead):
            known = known | evidence.limits
        # "$3.1k" isn't exact to the dollar, so it can only be right by coincidence.
        if match["scale"] or not _near(_amount(match), known):
            yield match[0].strip()
    text = AMOUNT.sub(_blank, text)
    yield from (match[0] for match in AMOUNT_IN_WORDS.finditer(text))

    for match in PERCENT.finditer(text):
        decimals = len(match[1].partition(".")[2])
        if not _near(_value(match[1]), evidence.percents, 0.5 * 10**-decimals + 1e-9):
            yield match[0]
    text = NOT_A_CLAIM.sub(_blank, PERCENT.sub(_blank, text))

    for match in CHART_COUNT.finditer(text):  # "the four charts below"
        if WORDS.get(match["count"].lower(), match["count"]) != str(len(evidence.charts)):
            yield match[0]
    text = CHART_COUNT.sub(_blank, text)

    # Digits first, so that "two purchases" and "2 purchases" are the same.
    text = WORD_COUNT.sub(lambda match: WORDS[match[1].lower()], text)
    years = {year for year, _ in evidence.months}
    for match in COUNT.finditer(text):
        count = _value(match["count"])
        is_year = count in years and "," not in match["count"]  # "every 2025 transaction"
        if not is_year and count not in evidence.transaction_counts:
            yield match[0]
    text = COUNT.sub(_blank, text)
    for match in MONTH_COUNT.finditer(text):
        months = int(match[1])
        if not (
            months in evidence.month_counts
            or months <= evidence.longest_list
            or _near(months, evidence.numbers)
        ):
            yield match[0]
    text = MONTH_COUNT.sub(_blank, text)

    for match in PLAIN.finditer(text):
        value = _value(match[0])
        is_year = YEAR.fullmatch(match[0]) is not None and value in years
        # A small number can be the model counting rows, as in "your top 3 categories".
        is_length = value.is_integer() and 0 < value <= evidence.longest_list
        known = evidence.amounts | evidence.transaction_counts  # a table can leave out the "$"
        decimals = len(match[0].partition(".")[2])
        calculated = _near(value, evidence.numbers, 0.5 * 10**-decimals + 1e-9)
        if not (is_year or is_length or calculated or _near(value, known)):
            yield match[0]


# Half can be 50%, 0.5 or a division by 2.
FRACTIONS: dict[str, list[float]] = {
    "half": [50, 0.5, 2],
    "third": [100 / 3, 1 / 3, 3],
    "quarter": [25, 0.25, 4],
    "double": [2],
    "twice": [2],
}
IN_WORDS = re.compile(rf"\b({'|'.join([*FRACTIONS, *WORDS])})\b", re.IGNORECASE)


def numbers_in(question: str) -> list[float]:
    """The numbers that the user gave, for calculations: "20%", "$10k", "half"."""
    _, text = _read_dates(_clean(question))
    numbers: list[float] = []
    for match in AMOUNT.finditer(text):
        scale = (match["scale"] or "").strip().lower()[:1]
        numbers.append(_amount(match) * {"k": 1e3, "t": 1e3, "m": 1e6, "b": 1e9}.get(scale, 1))
    text = AMOUNT.sub(_blank, text)
    for match in PERCENT.finditer(text):
        percent = _value(match[1])
        numbers += [percent, percent / 100, 100 - percent]  # "20% less" can also be 80% or 0.2
    numbers += [_value(match[0]) for match in PLAIN.finditer(PERCENT.sub(_blank, text))]
    for match in IN_WORDS.finditer(text):
        word = match[1].lower()
        numbers += FRACTIONS.get(word) or [float(WORDS[word])]
    return numbers


def _near(value: float, known: Iterable[float], tolerance: float = TOLERANCE) -> bool:
    # Signs are left out: a net of -$881 is also "$881 more than you earned".
    return any(abs(value - abs(each)) <= tolerance for each in known)


def _read_dates(text: str) -> tuple[list[_DateClaim], str]:
    """The dates in `text`, and the text without them."""
    claims: list[_DateClaim] = []
    for pattern in (ISO_DATE, SLASH_DATE):
        for match in pattern.finditer(text):
            day = match["day"]
            claims.append(
                _DateClaim(
                    match[0], int(match["month"]), int(match["year"]), int(day) if day else None
                )
            )
        text = pattern.sub(_blank, text)
    for match in NAMED_DATE.finditer(text):
        month = MONTH_NAMES.index(match["month"][:3].lower()) + 1
        short = match["short_year"]
        year = int(match["year"]) if match["year"] else 2000 + int(short) if short else None
        days = [int(match[f"day_{n}"]) for n in range(1, 5) if match[f"day_{n}"]]
        text_of = match[0].strip(" .")
        claims += [_DateClaim(text_of, month, year, day) for day in days]
        if not days:
            claims.append(_DateClaim(text_of, month, year))
    return claims, NAMED_DATE.sub(_blank, text)


def _years(claim: _DateClaim, evidence: _Evidence) -> set[int]:
    return {claim.year} if claim.year else {year for year, _ in evidence.months}


def _is_known_date(claim: _DateClaim, evidence: _Evidence) -> bool:
    years = _years(claim, evidence)
    known = [year for year in years if (year, claim.month) in evidence.months]
    if claim.day is None:
        return bool(known)
    # The first and last day of a month are only another way to name that month.
    return any(claim.day in (1, monthrange(year, claim.month)[1]) for year in known) or any(
        day in evidence.days for year in years for day in _as_date(year, claim.month, claim.day)
    )


def _as_date(year: int, month: int, day: int) -> list[date]:
    try:
        return [date(year, month, day)]
    except ValueError:  # 31 February
        return []


# "Highest" and "lowest"

LOWEST = r"lowest|smallest|the least"
HIGHEST = r"highest|largest|biggest|peak(?:ed)?|the most(?! recent)"
SUPERLATIVE = re.compile(rf"\b(?:(?P<lowest>{LOWEST})|(?P<highest>{HIGHEST}))\b", re.IGNORECASE)
# These compare with something other than the whole list, so there is nothing to look up.
QUALIFIED = re.compile(
    r"\b(?:second|third|fourth|fifth|next|another|one of|other|others|since|among|outside|except"
    r"|excluding|besides|apart|after|average|combined)\b|\bof the (?:last|past)\b"
    r"|\b(?:drop|fall|rise|jump|increase|decrease|change)\b",
    re.IGNORECASE,
)
SENTENCE_END = re.compile(r"\n|;|(?<=[.!?])\s+")
# "$3,241 (your lowest", "$3,241, the lowest", "$3,241 was your lowest", "$3,241 in May (the lowest"
LABEL_AFTER = re.compile(
    rf"(?:\s+in\s+{MONTH}(?:\s+\d{{4}})?)?"
    r"[\s(\[|,:-]*(?:(?:is|was|which is|which was)\s+)?(?:(?:your|the|its|a)\s+)?",
    re.IGNORECASE,
)
MONTH_THEN = re.compile(rf"\b({MONTH})(?:\s+\d{{4}})?$")
THEN_MONTHS = re.compile(
    r"\s*(?:(?:spending|income|net|savings)\s+)?(?:months?\s*)?(?:was|were|is|:)?\s*(?:in\s+)?"
    rf"(?P<months>{MONTH}(?:\s+\d{{4}})?(?:(?:\s*,\s*|\s+)(?:and\s+)?{MONTH}(?:\s+\d{{4}})?)*)"
)
IS_THE = re.compile(r"\s+(?:is|was)\s+(?:your|the|its)\s+$", re.IGNORECASE)
THEN_NOTHING = re.compile(r"[\s-]*(?:(?:spending|income|net)\s+)?(?:month\b|[.,]|$)", re.IGNORECASE)
LONGEST_GAP = 60
# What follows is about something else: "peaked in November, then fell to $2,680".
NEW_CLAUSE = re.compile(
    rf"\b(?:then|before|but|while|whereas|though|{LOWEST}|{HIGHEST})\b|,\s*and\b", re.IGNORECASE
)
IN_PARENTHESES = re.compile(r"[^()]*\)")


def _wrong_extremes(text: str, series: list[_Series]) -> Iterator[str]:
    for sentence in SENTENCE_END.split(text):
        if QUALIFIED.search(sentence):
            continue
        amounts = list(AMOUNT.finditer(sentence))
        for word in SUPERLATIVE.finditer(sentence):
            direction: Direction = "lowest" if word["lowest"] else "highest"
            before = [each for each in amounts if each.end() <= word.start()]
            after = [each for each in amounts if each.start() >= word.end()]
            # The word can belong to the amount before or after it. It is only wrong if neither
            # fits, because a false alarm costs the user a good answer.
            labelled: list[re.Match[str]] = []
            if before and LABEL_AFTER.fullmatch(sentence[before[-1].end() : word.start()]):
                labelled.append(before[-1])
            opened = sentence.rfind("(", 0, word.start()) > sentence.rfind(")", 0, word.start())
            closes = opened and IN_PARENTHESES.match(sentence, word.end())
            if after and not (closes and after[0].start() >= closes.end()):
                gap = sentence[word.end() : after[0].start()]
                if len(gap) <= LONGEST_GAP and not NEW_CLAUSE.search(gap):
                    labelled.append(after[0])
            if labelled:
                values = [_amount(each) for each in labelled]
                if not any(_may_be_extreme(value, direction, series) for value in values):
                    yield f"{labelled[0][0].strip()} as the {direction}"
            elif (months := _months_named(sentence, word)) and not _are_extreme_months(
                months, direction, series
            ):
                yield f"{' and '.join(months)} as the {direction}"


def _may_be_extreme(value: float, direction: Direction, series: list[_Series]) -> bool:
    lists = [
        each for each in series if any(_near(value, [known]) for known in each.values.values())
    ]
    if not lists:
        return True  # not from a list, so there is nothing to compare it with
    return any(
        not each.knows[direction]
        # "Your largest shortfall" is the lowest net, so words don't settle negative numbers.
        or any(known < 0 and _near(value, [known]) for known in each.values.values())
        or _near(value, [each.extreme(direction)])
        for each in lists
    )


def _months_named(sentence: str, word: re.Match[str]) -> list[str]:
    """The months right after the word, or the one it describes ("November was your lowest")."""
    if match := THEN_MONTHS.match(sentence, word.end()):
        return [each[0] for each in re.finditer(MONTH, match["months"])]
    # "November was your lowest month", not "the lowest category in November".
    if (lead := IS_THE.search(sentence[: word.start()])) and THEN_NOTHING.match(
        sentence, word.end()
    ):
        match = MONTH_THEN.search(sentence[: lead.start()])
        return [match[1]] if match else []
    return []


def _are_extreme_months(months: list[str], direction: Direction, series: list[_Series]) -> bool:
    lists = [each for each in series if each.by_month]
    wanted = {MONTH_NAMES.index(month[:3].lower()) + 1 for month in months}
    return not lists or any(
        not each.knows[direction]
        or wanted
        <= {
            int(group[5:7])
            for group, value in each.values.items()
            if value == each.extreme(direction)
        }
        for each in lists
    )
