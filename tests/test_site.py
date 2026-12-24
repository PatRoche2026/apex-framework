"""Keep the published case, source links and API reference in sync."""
import ast
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "docs/index.html").read_text(encoding="utf8")
README = (ROOT / "README.md").read_text(encoding="utf8")


class SiteTests(unittest.TestCase):
    def test_navigation_and_control_ids(self):
        ids = re.findall(r'\bid="([^"]+)"', HTML)
        self.assertEqual(len(ids), len(set(ids)))
        script = (ROOT / "docs/audit.js").read_text(encoding="utf8")
        self.assertIn('src="audit.js"', HTML)
        refs = re.findall(r'href="#([^"]+)"', HTML)
        refs.extend(re.findall(r"byId\('([^']+)'\)", script))
        self.assertFalse(set(refs) - set(ids))

    def test_relative_links(self):
        for href in re.findall(r'\]\(([^)]+)\)', README):
            if not href.startswith(("https://", "http://", "#")):
                self.assertTrue((ROOT / href).exists(), href)

    def test_documented_routes(self):
        tree = ast.parse((ROOT / "server.py").read_text(encoding="utf8"))
        routes = {
            (d.args[0].value, d.func.attr.upper())
            for fn in tree.body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            for d in fn.decorator_list if isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute) and isinstance(d.func.value, ast.Name)
            and d.func.value.id == "app" and d.func.attr in {"get", "post", "websocket"}
        }
        documented = set(re.findall(r"^\| `(/[^`]*)` \| (GET|POST) \|", README, re.M))
        documented.update((path, "WEBSOCKET") for path in re.findall(
            r"^\| `(/ws/[^`]+)` \|", README, re.M))
        self.assertEqual(routes, documented)
