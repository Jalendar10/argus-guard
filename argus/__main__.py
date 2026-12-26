"""python -m argus "text"   or   cat file | python -m argus"""
import json
import sys

from .guard import check

print(json.dumps(check(" ".join(sys.argv[1:]) or sys.stdin.read()), indent=2, ensure_ascii=False))
