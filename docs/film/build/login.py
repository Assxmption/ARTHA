# Opens a visible Chrome window on the ARTHA sign-in page. The USER signs in.
# We only check that *a* Supabase session key exists (never read its value),
# then close so the profile is saved for the headless capture run.
import time
from playwright.sync_api import sync_playwright
PROFILE = "profile"
with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(PROFILE, channel="chrome", headless=False,
            viewport={"width": 1280, "height": 860})
    pg = ctx.pages[0] if ctx.pages else ctx.new_page()
    pg.goto("http://localhost:5173/auth")
    pg.bring_to_front()
    t0 = time.time()
    while time.time() - t0 < 1800:
        try:
            ok = pg.evaluate("Object.keys(localStorage).some(k => k.startsWith('sb-') && k.endsWith('-auth-token'))")
        except Exception:
            ok = False
        if ok and "/auth" not in pg.url:
            print("SIGNED_IN", flush=True); time.sleep(3); break
        time.sleep(2)
    else:
        print("TIMEOUT", flush=True)
    ctx.close()
