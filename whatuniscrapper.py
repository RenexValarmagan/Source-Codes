import os, csv, time, re, random, json
from datetime import datetime
from urllib.parse import urlparse, parse_qs, urlencode, urlunparse, urljoin

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

# =========================
# CONFIG — tweak as needed
# =========================
REVIEWS_URL        = "https://www.whatuni.com/university-course-reviews/"
HEADLESS           = False            # keep visible to clear human checks if any
WAIT_SEC           = 25               # longer for slow hydration
THROTTLE_BASE      = 1.3
THROTTLE_JIT       = (0.4, 1.6)
MAX_PAGES_PER_RUN  = 3000
DEBUG_DIR          = "debug_pages"
PROFILE_ROOT       = os.path.join(os.getcwd(), "chrome_profile")  # local writable Chrome profile
PROFILE_DIR        = "Default"
RESUME_FILE        = "resume.json"
DEFAULT_CSV        = f"whatuni_reviews_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

STRICT_SEMANTIC_FIRST = True
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
ACCEPT_LANG = "en-GB,en-US;q=0.9,en;q=0.8"

# Accept short reviews too
MIN_WORDS = 2           # previously 8
MIN_CHARS = 12          # accept if >= 12 chars even if few words
CONTINUE_ON_EMPTY = True  # advance to next page if a page yields 0 after retries

# Page param names — prefer preserving what current URL uses
PAGE_KEYS = ("pageno", "page", "p", "currentPage", "pageNumber")

# =========================
# Sentiment (3 classes: 0=neg, 1=pos, 2=neutral)
# =========================
SIA = None
def _init_vader():
    global SIA
    try:
        import nltk
        from nltk.sentiment import SentimentIntensityAnalyzer
        try:
            SIA = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon")
            SIA = SentimentIntensityAnalyzer()
    except Exception:
        SIA = None
_init_vader()

POS_WORDS = set("""
excellent amazing outstanding fantastic great good supportive helpful engaging friendly enjoyable
love loved awesome brilliant superb impressive satisfied happy recommend welcoming
""".split())

NEG_WORDS = set("""
bad poor terrible awful horrible disappointing disorganised disorganized confusing
stressful frustrating delay delayed delays lack lacking worst hate unacceptable rubbish
""".split())

def fallback_sentiment(text: str) -> int:
    tokens = re.findall(r"[a-z']+", text.lower())
    pos = sum(1 for t in tokens if t in POS_WORDS)
    neg = sum(1 for t in tokens if t in NEG_WORDS)
    if pos - neg > 0: return 1
    if pos - neg < 0: return 0
    return 2

def sentiment_label(text: str) -> int:
    if SIA:
        try:
            comp = SIA.polarity_scores(text)["compound"]
            if comp >= 0.05: return 1
            if comp <= -0.05: return 0
            return 2
        except Exception:
            pass
    return fallback_sentiment(text)

# =========================
# Utils
# =========================
def jitter(): return THROTTLE_BASE + random.uniform(*THROTTLE_JIT)
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def save_html(driver, name):
    ensure_dir(DEBUG_DIR)
    path = os.path.join(DEBUG_DIR, f"{name}.html")
    with open(path, "w", encoding="utf-8") as f: f.write(driver.page_source)
    return path

def load_resume():
    if os.path.exists(RESUME_FILE):
        with open(RESUME_FILE, "r", encoding="utf-8") as f:
            d = json.load(f)
            return d.get("next_page", 1), d.get("csv", DEFAULT_CSV)
    return 1, DEFAULT_CSV

def save_resume(next_page, csv_path):
    with open(RESUME_FILE, "w", encoding="utf-8") as f:
        json.dump({"next_page": next_page, "csv": csv_path}, f)

def get_driver():
    ensure_dir(PROFILE_ROOT)
    opts = Options()
    if HEADLESS: opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1366,900")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)
    opts.add_argument(f"--user-agent={USER_AGENT}")
    opts.add_argument(f"--lang={ACCEPT_LANG}")
    opts.add_argument(f"--user-data-dir={PROFILE_ROOT}")
    opts.add_argument(f"--profile-directory={PROFILE_DIR}")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--remote-allow-origins=*")
    service = Service(ChromeDriverManager().install())
    try:
        driver = webdriver.Chrome(service=service, options=opts)
    except Exception:
        p = os.path.join(PROFILE_ROOT, "DevToolsActivePort")
        if os.path.exists(p):
            try: os.remove(p)
            except: pass
        driver = webdriver.Chrome(service=service, options=opts)
    driver.set_page_load_timeout(60)
    return driver

def accept_cookies_if_present(driver):
    for sel in [
        "#onetrust-accept-btn-handler","button#onetrust-accept-btn-handler",
        "button[aria-label*='Accept']","button[title*='Accept']",
        "button[class*='accept']","//button[normalize-space()='Accept']",
    ]:
        try:
            if sel.startswith("//"):
                btn = WebDriverWait(driver, 3).until(EC.element_to_be_clickable((By.XPATH, sel)))
            else:
                btn = WebDriverWait(driver, 3).until(EC.element_to_be_clickable((By.CSS_SELECTOR, sel)))
            driver.execute_script("arguments[0].click();", btn)
            time.sleep(0.3)
            return True
        except Exception:
            pass
    return False

def wait_for_reviews(driver, timeout=WAIT_SEC) -> bool:
    """Wait until at least one review is present (semantic node or a 'Reviewed:' marker)."""
    try:
        WebDriverWait(driver, timeout).until(
            EC.any_of(
                EC.presence_of_element_located((By.CSS_SELECTOR, "[itemprop='reviewBody']")),
                EC.visibility_of_element_located((By.XPATH, "//*[contains(., 'Reviewed:')]"))
            )
        )
        return True
    except Exception:
        return False

def anti_bot_detected(html: str) -> bool:
    h = html.lower()
    for n in ["access denied","verify you are human","unusual traffic","are you a bot",
              "checking your browser","forbidden","blocked","temporarily unavailable"]:
        if n in h: return True
    return False

def wait_until_unblocked(driver, page_idx: int, max_wait=240):
    print(f"[info] Solve any consent/bot check in the browser (timeout {max_wait}s)…")
    t0 = time.time()
    while time.time() - t0 < max_wait:
        time.sleep(2.5)
        if not anti_bot_detected(driver.page_source):
            return True
    return False

def normalize_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip()); return s.lower()

# =========================
# STRICT date/metadata removal
# =========================
EXCLUDE_PATTERNS = re.compile(
    r"^\s*(Reviewed:.*|Date reviewed:.*|University rating.*|\d+\s*reviews?|Student Reviewer|First gen student|SECOND YEAR|THIRD YEAR|FOURTH YEAR|\b[A-Z]{1,2}\b)$",
    re.IGNORECASE,
)

def clean_review_text(raw: str) -> str:
    """
    Clean a raw review block, stripping out metadata lines like 'Reviewed: 22 August 2025'.
    """
    lines = [l.strip() for l in raw.splitlines()]
    keep = []
    for l in lines:
        if not l:
            continue
        # drop date & metadata lines entirely
        if EXCLUDE_PATTERNS.match(l):
            continue
        if l.lower().startswith("reviewed:") or l.lower().startswith("date reviewed:"):
            continue
        keep.append(l)
    text = re.sub(r"\s{2,}", " ", " ".join(keep)).strip()
    return text

# =========================
# Extraction (semantic first, then card fallback)
# =========================
def extract_reviews_on_page(driver, global_seen_norm: set):
    page_seen_norm, results = set(), []

    # 1) semantic nodes (usually the 10 feedbacks)
    if STRICT_SEMANTIC_FIRST:
        bodies = driver.find_elements(By.CSS_SELECTOR, "[itemprop='reviewBody']")
        for b in bodies:
            txt = clean_review_text(b.text.strip())
            if not txt: continue
            if len(txt.split()) < MIN_WORDS and len(txt) < MIN_CHARS:
                continue
            norm = normalize_text(txt)
            if norm in page_seen_norm or norm in global_seen_norm: continue
            page_seen_norm.add(norm); results.append(txt)
        if len(results) >= 8:
            return results

    # 2) fallback: card-based (ancestor of "Reviewed:" or semantic)
    cards = []
    cards += driver.find_elements(By.XPATH, "//*[contains(., 'Reviewed:')]/ancestor::*[self::article or self::div][1]")
    bodies = driver.find_elements(By.CSS_SELECTOR, "[itemprop='reviewBody']")
    for b in bodies:
        try:
            container = b.find_element(By.XPATH, "ancestor::*[self::article or self::div][1]")
            cards.append(container)
        except Exception:
            cards.append(b)

    # de-dup elements
    seen_ids, uniq = set(), []
    for c in cards:
        cid = getattr(c, "id", None) or id(c)
        if cid not in seen_ids:
            seen_ids.add(cid); uniq.append(c)

    for card in uniq:
        cands = []
        for b in card.find_elements(By.CSS_SELECTOR, "[itemprop='reviewBody']"):
            t = clean_review_text(b.text.strip());  cands.append(t) if t else None
        if not cands:
            for p in card.find_elements(By.TAG_NAME, "p"):
                t = clean_review_text(p.text.strip()); cands.append(t) if t else None
        if not cands:
            t = clean_review_text(card.text.strip()); cands.append(t) if t else None
        if not cands: continue
        best = max(cands, key=len)
        if len(best.split()) < MIN_WORDS and len(best) < MIN_CHARS:
            continue
        norm = normalize_text(best)
        if norm in page_seen_norm or norm in global_seen_norm: continue
        page_seen_norm.add(norm); results.append(best)

    return results

# =========================
# Pagination helpers (preserve pageno/page)
# =========================
def detect_active_page_param(url: str) -> str:
    """Return the param key actually present in the URL, else default to 'pageno'."""
    q = parse_qs(urlparse(url).query)
    for k in PAGE_KEYS:
        if k in q:
            return k
    return "pageno"

def set_url_page_param(url: str, page: int, param_names=None) -> str:
    """
    Set the page number using the active param in the URL if available,
    otherwise fall back to provided param_names (or 'pageno' by default).
    Removes other page-like params to avoid conflicts.
    """
    pr = urlparse(url)
    q = parse_qs(pr.query)

    active = detect_active_page_param(url)
    target_keys = [active]

    if param_names:
        target_keys.extend([k for k in param_names if k not in target_keys])
    for k in PAGE_KEYS:
        if k not in target_keys:
            target_keys.append(k)

    for k in list(q.keys()):
        if k in PAGE_KEYS and k != target_keys[0]:
            q.pop(k, None)
    q[target_keys[0]] = [str(page)]

    new_q = urlencode(q, doseq=True)
    return urlunparse((pr.scheme, pr.netloc, pr.path, pr.params, new_q, pr.fragment))

def get_current_page_number(driver):
    for xp in ["//li[contains(@class,'active')]//a","//a[contains(@class,'active')]",
               "//li[contains(@aria-current,'page')]//a",
               "//nav//*[contains(@class,'active') and (self::a or self::span)]"]:
        try:
            el = driver.find_element(By.XPATH, xp); txt = el.text.strip()
            if txt.isdigit(): return int(txt)
        except Exception: pass
    try:
        q = parse_qs(urlparse(driver.current_url).query)
        for k in PAGE_KEYS:
            if k in q and q[k] and q[k][0].isdigit():
                return int(q[k][0])
    except Exception: pass
    return None

def is_http_url(url: str) -> bool:
    try:
        p = urlparse(url)
        return p.scheme in ("http", "https")
    except Exception:
        return False

def make_absolute(base_url: str, href: str):
    if not href: return None
    href = href.strip()
    if href in ("#", "javascript:void(0)", "javascript:;", "javascript://"):
        return None
    if is_http_url(href): return href
    return urljoin(base_url, href)

def get_next_page_element_or_href(driver, want_page: int):
    # rel=next first
    try:
        a = driver.find_element(By.CSS_SELECTOR, "a[rel='next']")
        href = a.get_attribute("href") or ""
        abs_href = make_absolute(driver.current_url, href)
        if abs_href:
            return (None, abs_href)
        return (a, None)  # click if href junk
    except Exception:
        pass

    # numbered page link/button == want_page
    xps = [
        f"//a[normalize-space()='{want_page}']",
        f"//button[normalize-space()='{want_page}']",
        f"//li//a[normalize-space()='{want_page}']",
        f"//a[.//span[normalize-space()='{want_page}']]",
    ]
    for xp in xps:
        try:
            el = driver.find_element(By.XPATH, xp)
            href = el.get_attribute("href") or ""
            abs_href = make_absolute(driver.current_url, href)
            return (None, abs_href) if abs_href else (el, None)
        except Exception:
            continue

    # last resort: synthesize using the same param as current URL
    return (None, set_url_page_param(driver.current_url, want_page))

# =========================
# Main (resume + 3-class sentiment)
# =========================
def scrape_reviews():
    start_page, csv_path = load_resume()
    abs_csv = os.path.abspath(csv_path)
    first_run = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    print(f"Resuming at page {start_page} -> CSV: {abs_csv}")

    driver = get_driver()
    total_written = 0
    global_seen_norm = set()

    with open(abs_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if first_run:
            w.writerow(["Review","Label"])  # Label: 0=neg, 1=pos, 2=neutral

        try:
            # go to start page (preserve whatever page param is present in REVIEWS_URL)
            driver.get(set_url_page_param(REVIEWS_URL, start_page))
            accept_cookies_if_present(driver)
            wait_for_reviews(driver)
            time.sleep(jitter())

            page = start_page
            stall_streak = 0

            for _ in range(MAX_PAGES_PER_RUN):
                # handle bot wall if any
                if anti_bot_detected(driver.page_source):
                    save_html(driver, f"blocked_page_{page}")
                    print(f"[info] Block at page {page}. Please solve in the browser window.")
                    if not wait_until_unblocked(driver, page):
                        print("[warn] Could not clear block. Saving checkpoint and exiting.")
                        save_resume(page, abs_csv)
                        return

                # ensure reviews present before extraction
                if not wait_for_reviews(driver, timeout=WAIT_SEC):
                    success = False
                    for _try in range(3):
                        accept_cookies_if_present(driver)
                        time.sleep(0.5)
                        if wait_for_reviews(driver, timeout=10):
                            success = True; break
                        driver.refresh()
                        wait_for_reviews(driver, timeout=WAIT_SEC)
                        time.sleep(jitter())
                    if not success:
                        save_html(driver, f"empty_page_{page}")
                        if not CONTINUE_ON_EMPTY:
                            print(f"[warn] No visible reviews on page {page}. Saving checkpoint and exiting.")
                            save_resume(page, abs_csv)
                            return

                # extract
                page_reviews = extract_reviews_on_page(driver, global_seen_norm)
                if not page_reviews and CONTINUE_ON_EMPTY:
                    print(f"[warn] No extracted reviews on page {page}; will attempt to advance anyway.")
                wrote = 0
                for r in page_reviews:
                    norm = normalize_text(r)
                    if norm in global_seen_norm: continue
                    global_seen_norm.add(norm)
                    lbl = sentiment_label(r)
                    w.writerow([r, lbl])
                    wrote += 1; total_written += 1
                if page_reviews or not CONTINUE_ON_EMPTY:
                    print(f"Page {page}: wrote {wrote} labeled reviews.")
                f.flush()

                # ---- compute and save next checkpoint ----
                curr = get_current_page_number(driver)
                next_guess = (curr + 1) if curr and curr >= page else (page + 1)
                save_resume(next_guess, abs_csv)

                # ---- robust navigation to the next page (preserve active param) ----
                before = driver.current_url
                elem, url = get_next_page_element_or_href(driver, next_guess)

                try:
                    if url:
                        driver.get(url)
                    elif elem:
                        driver.execute_script("arguments[0].click();", elem)
                    else:
                        driver.get(set_url_page_param(driver.current_url, next_guess))
                except Exception:
                    driver.get(set_url_page_param(driver.current_url, next_guess))

                accept_cookies_if_present(driver)
                wait_for_reviews(driver)
                time.sleep(jitter())

                # if URL didn't change, try again (still preserving param)
                if driver.current_url == before:
                    stall_streak += 1
                    try:
                        el2, url2 = get_next_page_element_or_href(driver, next_guess)
                        if url2:
                            driver.get(url2)
                        elif el2:
                            driver.execute_script("arguments[0].click();", el2)
                        else:
                            driver.get(set_url_page_param(driver.current_url, next_guess))
                        accept_cookies_if_present(driver)
                        wait_for_reviews(driver)
                        time.sleep(jitter())
                    except Exception:
                        driver.get(set_url_page_param(driver.current_url, next_guess))
                        accept_cookies_if_present(driver)
                        wait_for_reviews(driver)
                        time.sleep(jitter())
                else:
                    stall_streak = 0

                if stall_streak >= 3:
                    print("[info] Navigation appears stuck. Saving checkpoint and exiting.")
                    save_resume(next_guess, abs_csv)
                    return

                page = next_guess

        finally:
            driver.quit()

    print(f"Done. Wrote {total_written} new labeled reviews. CSV: {abs_csv}")
    # resume.json already points to the next page

if __name__ == "__main__":
    scrape_reviews()
