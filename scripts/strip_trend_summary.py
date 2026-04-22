"""One-off: remove 趋势摘要 from company_financial_data.json"""
import json
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "data" / "samples" / "company_financial_data.json"
d = json.loads(p.read_text(encoding="utf-8"))
removed = 0
for k, v in list(d.items()):
    if k.startswith("_"):
        continue
    if isinstance(v, dict) and "趋势摘要" in v:
        del v["趋势摘要"]
        removed += 1
p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Removed 趋势摘要 from {removed} company blocks.")
