"""Every SEM-column panel must name the sources of its equations, without shadowing the optics SOURCES table."""
import ast
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_every_component_has_a_source_line():
    names = list(json.load(open(os.path.join(ROOT, "app", "assets", "sem_column_hotspots.json")))["hotspots"])
    tree = ast.parse(open(os.path.join(ROOT, "app", "app_column.py")).read())
    eq = None
    assigned = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigned.append(t.id)
                    if t.id == "EQ_SOURCES":
                        eq = ast.literal_eval(node.value)
    assert eq is not None
    assert "SOURCES" not in assigned          # would shadow semtwin.optics.SOURCES used by the probe panels
    for n in names:
        assert n in eq and len(eq[n]) > 40, n
