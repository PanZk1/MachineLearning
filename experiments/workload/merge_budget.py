"""Concatenate budget-sweep summaries into one table."""
from __future__ import annotations

import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
rows = []
for summary_path in sorted(root.glob('*/summary.json')):
    summary = json.loads(summary_path.read_text())
    rows.extend(summary['rows'])
rows.sort(key=lambda r: (r['budget_scale'], r['strategy']))
(root / 'summary.json').write_text(json.dumps(dict(rows=rows), indent=2))
print('budget rows', len(rows))
