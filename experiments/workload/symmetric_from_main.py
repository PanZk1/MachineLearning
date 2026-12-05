"""Copy the symmetric-budget rows (add/delete at 10%) from the main summary."""
from __future__ import annotations

import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
main = json.loads((root / 'summary.json').read_text())['rows']
rows = [r for r in main if r['mode'] in ('add', 'delete')]
target = root / 'direction' / 'symmetric'
target.mkdir(parents=True, exist_ok=True)
(target / 'summary.json').write_text(json.dumps(dict(rows=rows), indent=2))
print('symmetric rows copied', len(rows))
