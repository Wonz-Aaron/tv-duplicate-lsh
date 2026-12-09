"""MSMP+ data cleaning (Hartveld et al. 2018, Sect. 3.1, Table 1).

Three steps from the paper:
  1. unify the representations of the units inch and hertz;
  2. lowercase everything;
  3. remove spaces and non-alphanumeric characters in front of the unit.

Table 1: 'Inch', 'inches', '"', '-inch', ' inch'  -> 'inch'
         'Hertz', 'hertz', 'Hz', 'HZ', ' hz', '-hz' -> 'hz'

D2: the paper's own example ("'23 Inch' becomes '23 inch'") keeps the space,
which contradicts step 3; we follow step 3 ("23inch"). In the data the inch
quote also appears as '”', '″' and "''"; these are treated like '"'.
Step 3 is applied when the unit follows a number: in the data only spaces,
tabs and hyphens occur between a number and a unit. A quote that does not
follow a digit (e.g. a quoted word) is left alone.

Only text goes in; the function never sees labels.
"""

from __future__ import annotations

import re

# Words (step 1): whole words only, so e.g. 'pinches' or 'khz' are not touched.
_INCH_WORD = re.compile(r"(?<![a-z])(?:inches|inch(?![a-z]))")
_HZ_WORD = re.compile(r"(?<![a-z])(?:hertz|hz(?![a-z]))")
# Step 3: a number, then spaces/hyphens, then the unit -> number + unit.
_NUM_SEP_UNIT = re.compile(r"(?<=\d)[\s\-]+(?=(?:inch|hz)(?![a-z]))")
# Inch quote directly after a number (spaces allowed in between).
_INCH_QUOTE = re.compile(r"(?<=\d)\s*(?:\"|”|″|'')")


def clean(text: str) -> str:
    """Apply MSMP+ cleaning to one title or one key-value value."""
    s = text.lower()                          # step 2 (done first so step 1 is case-free)
    s = _INCH_QUOTE.sub("inch", s)            # step 1: '"' and its variants
    s = _INCH_WORD.sub("inch", s)             # step 1: inches/inch
    s = _HZ_WORD.sub("hz", s)                 # step 1: hertz/hz
    return _NUM_SEP_UNIT.sub("", s)           # step 3: '46 inch', '46-inch' -> '46inch'
