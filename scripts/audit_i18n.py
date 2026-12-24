"""
StatLLM End-to-End Bilingual Purity Audit (Playwright).

Verifies that `lang=en` renders ZERO leaked Chinese characters across:
- Identification Lab (initial & post-evaluation)
- Probe dropdown options
- Single-Probe Lab
- Methodology / Theory tab (populated from `methodology_i18n.js`)
- Benchmark Database tab & Import modal
- Dynamic EN -> ZH -> EN toggle

Safe by default: when no target server URL is passed and `PORT` is not already
serving, spins up an ephemeral FastAPI server backed by a temporary seeded DB
(never touching `statllm.db`). Exits non-zero if any CJK leak is detected.
"""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading
import time
from typing import Iterator, Optional

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CHINESE_CHAR_REGEX = re.compile(r"[\u4e00-\u9fff]")


def _find_fallback_chromium() -> Optional[str]:
    """Finds an installed Playwright Chromium executable if version revisions drift."""
    cache_root = Path.home() / ".cache" / "ms-playwright"
    if not cache_root.is_dir():
        return None
    candidates = []
    for pattern in ("chromium_headless_shell-*", "chromium-*"):
        for d in sorted(cache_root.glob(pattern), reverse=True):
            for bin_name in ("chrome-headless-shell", "chrome"):
                for match in d.rglob(bin_name):
                    if match.is_file() and os.access(match, os.X_OK):
                        candidates.append(str(match))
    return candidates[0] if candidates else None


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _ensure_server(explicit_url: Optional[str]) -> Iterator[str]:
    if explicit_url:
        yield explicit_url.rstrip("/")
        return

    env_port = int(os.environ.get("PORT", "8008"))
    if _is_port_open("127.0.0.1", env_port):
        yield f"http://127.0.0.1:{env_port}"
        return

    import uvicorn
    from statllm.database import Database
    from statllm.seed_data import seed_database
    from web.app import create_app

    port = _pick_free_port()
    with tempfile.TemporaryDirectory(prefix="statllm_i18n_audit_") as tmp_dir:
        tmp_db_path = os.path.join(tmp_dir, "audit_temp.db")
        db = Database(tmp_db_path)
        seed_database(db, samples_per_probe=15)
        app = create_app(db_path=tmp_db_path)

        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        deadline = time.time() + 15.0
        while time.time() < deadline and not _is_port_open("127.0.0.1", port):
            time.sleep(0.1)
        if not _is_port_open("127.0.0.1", port):
            raise RuntimeError(f"Failed to start ephemeral audit server on 127.0.0.1:{port}")

        try:
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=5.0)


def _launch_chromium(p):
    try:
        return p.chromium.launch()
    except Exception:
        exe = _find_fallback_chromium()
        if exe:
            return p.chromium.launch(executable_path=exe)
        raise


def audit(
    server_url: Optional[str] = None,
    screenshots_dir: Optional[str] = None,
    allow_external_cdn: bool = False,
) -> int:
    if screenshots_dir:
        os.makedirs(screenshots_dir, exist_ok=True)
    findings = []

    def snap(page, filename: str, full_page: bool = True) -> None:
        if screenshots_dir:
            page.screenshot(path=os.path.join(screenshots_dir, filename), full_page=full_page)

    with _ensure_server(server_url) as base_url, sync_playwright() as p:
        browser = _launch_chromium(p)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()
        if not allow_external_cdn:
            page.route(
                "**/*",
                lambda route: route.continue_()
                if route.request.url.startswith(base_url) or route.request.url.startswith("data:")
                else route.abort(),
            )

        def check_elements(context_name: str) -> None:
            title = page.title()
            if CHINESE_CHAR_REGEX.search(title):
                findings.append({
                    "context": context_name,
                    "target": "document.title",
                    "text": title,
                    "chinese": "".join(CHINESE_CHAR_REGEX.findall(title)),
                })

            found_in_dom = page.evaluate("""() => {
                const re = /[\\u4e00-\\u9fff]/;
                const hits = [];
                const skip = new Set(["script", "style", "noscript", "svg", "path"]);
                for (const el of document.querySelectorAll("*")) {
                    const tag = el.tagName.toLowerCase();
                    if (skip.has(tag)) continue;
                    const texts = [];
                    if (el.childNodes.length === 1 && el.childNodes[0].nodeType === 3) {
                        texts.push({type: "textNode", val: el.textContent || ""});
                    } else if (el.children.length === 0 && el.innerText) {
                        texts.push({type: "innerText", val: el.innerText});
                    }
                    if (el.placeholder) texts.push({type: "placeholder", val: el.placeholder});
                    if (el.title) texts.push({type: "title", val: el.title});
                    if (el.dataset && el.dataset.tooltip) texts.push({type: "tooltip", val: el.dataset.tooltip});
                    for (const item of texts) {
                        if (re.test(item.val)) {
                            hits.push({
                                type: item.type,
                                element: `<${tag}> ${el.outerHTML.substring(0, 100)}`,
                                text: item.val.substring(0, 120).trim(),
                            });
                        }
                    }
                }
                return hits;
            }""")
            for hit in found_in_dom:
                findings.append({
                    "context": context_name,
                    "type": hit["type"],
                    "element": hit["element"],
                    "text": hit["text"],
                    "chinese": "".join(sorted(set(CHINESE_CHAR_REGEX.findall(hit["text"])))),
                })

        print(f"1. Navigating to {base_url}/?lang=en ...")
        page.goto(f"{base_url}/?lang=en", wait_until="domcontentloaded")
        page.wait_for_selector(".row-probe-select option", state="attached", timeout=10000)
        time.sleep(0.5)

        snap(page, "en_tab_lab_initial.png")
        check_elements("Tab 1 - Lab (Initial)")

        print("2. Verifying all probe dropdown options in English...")
        options = page.evaluate("""() => {
            const select = document.querySelector('.row-probe-select');
            return Array.from(select.options).map(o => ({val: o.value, text: o.text}));
        }""")
        for opt in options:
            if CHINESE_CHAR_REGEX.search(opt["text"]):
                findings.append({
                    "context": "Probe Options",
                    "target": f"option[{opt['val']}]",
                    "text": opt["text"],
                    "chinese": "".join(CHINESE_CHAR_REGEX.findall(opt["text"])),
                })

        print("3. Adding English probe rows (Int, Letter, Prime)...")
        page.fill(".row-raw-text", "[1700, 64000, 92000, 8000, 41000]")

        page.click("button:has-text('Add Probe Record')")
        time.sleep(0.2)
        rows = page.query_selector_all(".submission-row")
        if len(rows) >= 2:
            rows[1].query_selector(".row-probe-select").select_option("arr_letter5")
            time.sleep(0.2)
            rows[1].query_selector(".row-raw-text").fill('["K", "W", "B", "R", "M"]')

        page.click("button:has-text('Add Probe Record')")
        time.sleep(0.2)
        rows = page.query_selector_all(".submission-row")
        if len(rows) >= 3:
            rows[2].query_selector(".row-probe-select").select_option("arr_prime5")
            time.sleep(0.2)
            rows[2].query_selector(".row-raw-text").fill("[11, 23, 47, 71, 89]")

        snap(page, "en_tab_lab_inputs.png")

        print("4. Executing statistical evaluation...")
        page.click("#run-eval-btn")
        page.wait_for_selector("#results-area:not(.hidden)", timeout=10000)
        time.sleep(0.6)
        snap(page, "en_tab_lab_evaluated.png")
        check_elements("Tab 1 - Lab (Evaluated)")

        print("4b. Checking Tab - Single-Probe Lab...")
        page.click("#tab-matrix-btn")
        time.sleep(0.6)
        snap(page, "en_tab_matrix.png")
        check_elements("Tab - Single-Probe Lab")

        print("5. Checking Tab 2 - Theory (single-source methodology_i18n.js)...")
        page.click("#tab-theory-btn")
        time.sleep(0.6)
        theory_text_len = page.evaluate("() => (document.getElementById('tab-theory')?.innerText || '').trim().length")
        if theory_text_len < 500:
            findings.append({
                "context": "Tab 2 - Theory",
                "target": "#tab-theory",
                "text": f"Theory tab unexpectedly empty ({theory_text_len} chars)",
                "chinese": "",
            })
        snap(page, "en_tab_theory.png")
        check_elements("Tab 2 - Theory")

        print("6. Checking Tab 3 - Database...")
        page.click("#tab-db-btn")
        time.sleep(0.5)
        snap(page, "en_tab_database.png")
        check_elements("Tab 3 - Database")

        print("7. Checking Import Modal...")
        page.click("#btn-import-archive")
        time.sleep(0.3)
        snap(page, "en_modal_import.png", full_page=False)
        check_elements("Modal - Import Archive")
        page.click("button:has-text('Cancel')")
        time.sleep(0.3)

        print("8. Testing dynamic toggle EN -> ZH -> EN...")
        page.click("#tab-lab-btn")
        time.sleep(0.3)
        page.click("#lang-toggle-btn")
        time.sleep(0.5)
        snap(page, "zh_tab_lab_evaluated.png")
        page.click("#lang-toggle-btn")
        time.sleep(0.5)
        snap(page, "en_tab_lab_after_toggle.png")
        check_elements("Tab 1 - Lab (After toggle back to EN)")

        browser.close()

    print("\n=================== AUDIT SUMMARY ===================")
    print(f"Total issues flagged in English mode: {len(findings)}")
    seen = set()
    deduped = []
    for f in findings:
        key = (f["context"], f.get("target", f.get("element", "")), f["text"])
        if key not in seen:
            seen.add(key)
            deduped.append(f)

    if deduped:
        print(f"FAILED: Found {len(deduped)} issue(s) in English mode:")
        for i, f in enumerate(deduped, 1):
            print(f"\n[{i}] Context: {f['context']}")
            print(f"    Target: {f.get('target', f.get('element', ''))}")
            print(f"    Chinese characters: {f['chinese']}")
            print(f"    Text: {repr(f['text'])}")
        return 1

    print("SUCCESS! Zero Chinese characters detected across all English views, controls, theory tab, and evaluations!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end Playwright bilingual i18n purity audit.")
    parser.add_argument("--url", default=None, help="Target server base URL (auto-starts temp server if omitted)")
    parser.add_argument("--screenshots-dir", default=None, help="Optional directory to save audit screenshots")
    parser.add_argument("--allow-external-cdn", action="store_true", help="Allow external CDN requests during audit")
    args = parser.parse_args()
    return audit(
        server_url=args.url,
        screenshots_dir=args.screenshots_dir,
        allow_external_cdn=args.allow_external_cdn,
    )


if __name__ == "__main__":
    sys.exit(main())
