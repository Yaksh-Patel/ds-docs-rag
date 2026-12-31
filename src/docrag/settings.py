"""The one configuration, chosen on the dev questions and used everywhere after that."""

CHUNKS = "fixed"
FINAL = {"k": 5, "method": "hybrid"}
ATLAS = True  # search ML Atlas as well as the docs, unless told otherwise (see evalset/ATLAS_PLAN.md)
