"""Normalize register fields while retaining separate evidence for each field."""
import csv
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from functools import lru_cache


MISSING = {"", "-", "--", "n/a", "n.a.", "null", "none", "unknown", "0000-00-00"}
TOKEN = re.compile(r"[^\W_]+")
TRANSLITERATION = str.maketrans({"ł": "l", "ø": "o", "đ": "d", "æ": "ae", "œ": "oe"})
ABBREVIATIONS = {
    "assoc": "associates", "bros": "brothers", "chem": "chemicals",
    "ent": "enterprises", "grp": "group", "hldgs": "holdings", "indl": "industrial",
    "inds": "industries", "intl": "international", "mfg": "manufacturing",
    "natl": "national", "pharma": "pharmaceuticals", "svcs": "services",
    "sys": "systems", "tech": "technologies", "trdg": "trading",
}
STREET_WORDS = {
    "ave": "avenue", "av": "avenue", "blvd": "boulevard", "ctr": "center",
    "centre": "center", "ct": "court", "dist": "district", "fl": "floor",
    "hwy": "highway", "ind": "industrial", "ln": "lane", "rd": "road",
    "sq": "square", "st": "street", "ste": "suite",
}
LEGAL_SUFFIXES = {
    "ag": ("ag", "a g", "aktiengesellschaft"),
    "bv": ("bv", "b v", "besloten vennootschap"),
    "co": ("co", "company"),
    "co_ltd": ("co ltd", "co limited", "company limited"),
    "corp": ("corp", "corporation"),
    "fze": ("fze", "f z e", "free zone establishment"),
    "fzco": ("fzco", "f z c o", "fzc", "f z c", "free zone company"),
    "gmbh": ("gmbh", "g m b h", "gesellschaft mit beschrankter haftung"),
    "inc": ("inc", "incorporated", "i n c"),
    "kk": ("kk", "k k", "kabushiki kaisha"),
    "llc": ("llc", "l l c", "limited liability company"),
    "llp": ("llp", "l l p", "limited liability partnership"),
    "lp": ("lp", "l p", "limited partnership"),
    "ltd": ("ltd", "limited", "l t d"),
    "ltda": ("ltda", "l t d a", "limitada"),
    "nv": ("nv", "n v", "naamloze vennootschap"),
    "plc": ("plc", "p l c", "public limited company"),
    "private_ltd": ("private limited", "pvt limited", "private ltd", "pvt ltd", "p ltd"),
    "pte_ltd": ("pte ltd", "pte limited", "p t e ltd", "p t e limited"),
    "sa": ("sa", "s a", "societe anonyme", "sociedade anonima", "sociedad anonima"),
    "sarl": ("sarl", "s a r l", "societe a responsabilite limitee"),
    "sas": ("sas", "s a s", "societe par actions simplifiee"),
    "srl": ("srl", "s r l", "societa a responsabilita limitata"),
}
SUFFIX_LOOKUP = {variant: code for code, variants in LEGAL_SUFFIXES.items() for variant in variants}
SUFFIX_PATTERN = re.compile(
    r" ("
    + "|".join(sorted(SUFFIX_LOOKUP, key=lambda text: (-len(text), text)))
    + r")$"
)

MONTHS = {}
for month, variants in enumerate((
    "jan january janvier januar janeiro",
    "feb february fev fevr fevrier februar fevereiro",
    "mar march mars marz maerz marco",
    "apr april avr avril abr abril",
    "may mai maio",
    "jun june juin juni junho",
    "jul july juillet juil juli julho",
    "aug august aout ago agosto",
    "sep sept september septembre setembro",
    "oct october octobre okt oktober out outubro",
    "nov november novembre novembro",
    "dec december decembre dez dezember dezembro",
), 1):
    MONTHS.update(dict.fromkeys(variants.split(), month))
YEAR_FIRST = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
YEAR_LAST = re.compile(r"(\d{1,2})([-/.])(\d{1,2})\2(\d{2}|\d{4})")


def clean(value):
    text = (value or "").strip()
    return "" if text.casefold() in MISSING else text


def words(value):
    text = unicodedata.normalize("NFKD", value.casefold()).translate(TRANSLITERATION)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return TOKEN.findall(text)


@lru_cache(maxsize=8192)
def normalize_name(value):
    tokens = words(clean(value).replace("&", " and "))
    normalized = " ".join(tokens)
    suffix = SUFFIX_PATTERN.search(normalized)
    core = normalized[:suffix.start()] if suffix else normalized
    tokens = core.split()
    core = " ".join(ABBREVIATIONS.get(word, word) for word in tokens)
    return normalized, core, SUFFIX_LOOKUP[suffix[1]] if suffix else ""


@lru_cache(maxsize=4096)
def normalize_city(value):
    return " ".join(words(clean(value))).replace(" ", "")


@lru_cache(maxsize=8192)
def normalize_address(value):
    tokens = words(clean(value))
    address = " ".join(STREET_WORDS.get(word, word) for word in tokens)
    number = next((word.lstrip("0") or "0" for word in tokens if word.isdecimal()), "")
    return address, number


def pack_date(year, month, day):
    try:
        date(year, month, day)
    except ValueError:
        return 0
    return year * 10_000 + month * 100 + day


def expand_year(token):
    numeric = int(token)
    return numeric if len(token) == 4 else (2000 if numeric < 30 else 1900) + numeric


@lru_cache(maxsize=32768)
def parse_date(value):
    """Return (year, preferred YYYYMMDD, alternate YYYYMMDD), using 0 for unknown."""
    text = clean(value)
    if re.fullmatch(r"\d{4}", text):
        year = int(text)
        return (year, 0, 0) if year else (0, 0, 0)

    iso = YEAR_FIRST.fullmatch(text)
    if iso:
        year, month, day = map(int, iso.groups())
        full = pack_date(year, month, day)
        return (year, full, 0) if full else (0, 0, 0)

    numeric = YEAR_LAST.fullmatch(text)
    if numeric:
        left, sep, right, y = numeric.groups()
        day, month, year = int(left), int(right), expand_year(y)
        preferred = pack_date(year, month, day)
        swapped = pack_date(year, day, month)
        if sep == "/" and preferred and swapped and preferred != swapped:
            return year, preferred, swapped
        full = preferred or swapped
        return (year, full, 0) if full else (0, 0, 0)

    parts = words(text)
    if len(parts) == 3:
        if parts[0] in MONTHS:
            parts[0], parts[1], parts[2] = parts[1], parts[0], parts[2]
        elif len(parts[0]) == 4 and parts[0].isdecimal():
            parts[0], parts[2] = parts[2], parts[0]
        d, m, y = parts
        if re.fullmatch(r"\d{1,2}", d) and m in MONTHS and re.fullmatch(r"\d{2}|\d{4}", y):
            year = expand_year(y)
            full = pack_date(year, MONTHS[m], int(d))
            if full:
                return year, full, 0
    return 0, 0, 0


@dataclass(frozen=True, slots=True)
class Record:
    record_id: str
    name: str
    core: str
    compact: str
    suffix: str
    first: str
    jurisdiction: str
    city: str
    address: str
    number: str
    year: int
    date: int
    alternate: int


def read_register(path):
    with open(path, encoding="utf-8-sig", newline="") as source:
        records = []
        ids = set()
        for row in csv.DictReader(source):
            record_id = row["record_id"].strip()
            if not record_id or record_id in ids:
                raise ValueError(f"{path}: blank or repeated record_id {record_id!r}")
            ids.add(record_id)
            name, core, suffix = normalize_name(row["name"])
            address, number = normalize_address(row["address_line"])
            year, full_date, alternate = parse_date(row["incorporated"])
            records.append(Record(
                record_id, name, core, core.replace(" ", ""), suffix, core.partition(" ")[0],
                clean(row["jurisdiction"]).upper(), normalize_city(row["city"]), address,
                number, year, full_date, alternate,
            ))
    return records
