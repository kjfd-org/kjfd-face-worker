"""KJFD face worker. Runs on GitHub Actions (see .github/workflows/faces.yml). Code only: no photos or data are stored in this repo.
Flow: read hand-named faces (the ground truth) and the People "Needs review" rows from the app, make a face fingerprint for each with the
free InsightFace model, compare, run a self-test on the known faces, send decisions (the app applies them only when an admin has switched
automatic naming on, logs every one, and can undo them) and a heartbeat. Hand labels are never written by this worker."""
import os, sys, json, time, urllib.request, urllib.error, io, base64, collections
import numpy as np, cv2
from insightface.app import FaceAnalysis

BASE = os.environ.get("KJFD_APP_URL", "https://app.kjfd.org").rstrip("/")
TOKEN = os.environ["FACE_WORKER_TOKEN"]
BUDGET = float(os.environ.get("RUN_SECONDS", "600"))   # stop starting new work after this many seconds
MAXROWS = max(3000, int(os.environ.get("MAX_ROWS", "300")))
RESCORE_ALL = True   # Dec 9: after loosening, review rows get most of the run (the photo scan is finished)
T0 = time.time()
CACHE = os.environ.get("CACHE_DIR", ".cache"); os.makedirs(CACHE, exist_ok=True)

def call(method, path, body=None, raw=False):
    req = urllib.request.Request(BASE + path, method=method, data=json.dumps(body).encode() if body is not None else None,
        headers={"x-kjfd-face": TOKEN, "origin": BASE, "x-kjfd": "1", "content-type": "application/json", "user-agent": "kjfd-face-worker"})
    a = 0
    while True:
        try:
            with urllib.request.urlopen(req, timeout=60) as r: d = r.read(); return d if raw else json.loads(d)
        except urllib.error.HTTPError as e:
            if e.code == 429 and a < 12: a += 1; time.sleep(20); continue   # the app allows 1,500 requests a minute per address: wait it out instead of failing the run
            if e.code in (404,) or a >= 2: raise
        except Exception:
            if a >= 2: raise
        time.sleep(2 + 3 * a); a += 1

def paged(path, key="rows", step=500, cap=100000):
    out, after = [], ""
    while len(out) < cap:
        rows = call("GET", f"{path}{'&' if '?' in path else '?'}after={after}&limit={step}")[key]
        if not rows: break
        out += rows; after = rows[-1].get("face_id") or rows[-1].get("rid")
    return out

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"]); app.prepare(ctx_id=-1, det_size=(1280, 1280))
imgs = {}; dets = {}; TM = {"dl": 0.0, "det": 0.0, "n": 0}
def image(item):
    if item not in imgs:
        if len(imgs) > 40: imgs.clear(); dets.clear()
        t = time.time()
        try: imgs[item] = cv2.imdecode(np.frombuffer(call("GET", f"/api/face-worker/img/{item}", raw=True), np.uint8), cv2.IMREAD_COLOR)
        except Exception: imgs[item] = None
        TM["dl"] += time.time() - t; TM["n"] += 1
    return imgs[item]
def detect(item):
    """faces found in the photo, cached so several review rows on one photo cost one detection"""
    im = image(item)
    if im is None: return []
    if item not in dets:
        t = time.time(); dets[item] = app.get(im); TM["det"] += time.time() - t
    return dets[item]
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0
def embed(row):
    """fingerprint of the face at row's box; None if no detected face lines up with it"""
    try: bb = json.loads(row["bbox"]) if isinstance(row["bbox"], str) else row["bbox"]
    except Exception: return None
    im = image(row["item_id"])
    if im is None or not bb or not row.get("img_w"): return None
    H, W = im.shape[:2]; sx, sy = W / float(row["img_w"]), H / float(row["img_h"])
    box = [bb[0]*sx, bb[1]*sy, bb[2]*sx, bb[3]*sy]
    best = max(detect(row["item_id"]), key=lambda f: iou(f.bbox, box), default=None)
    if best is None or iou(best.bbox, box) < 0.25: return None
    e = best.normed_embedding.astype(np.float32); return e

def enc(e): return base64.b64encode(e.astype(np.float16).tobytes()).decode()
def dec(s): return np.frombuffer(base64.b64decode(s), np.float16).astype(np.float32)

def main():
    cfg = call("GET", "/api/face-worker/cfg")
    # 1. reference fingerprints from hand-named faces (cached between runs)
    cf = os.path.join(CACHE, "refs.json"); cache = json.load(open(cf)) if os.path.exists(cf) else {}
    refs = paged("/api/face-worker/refs?all=1"); hand = {r["face_id"] for r in refs if r.get("hand")}; byp = collections.defaultdict(list); newvec = []
    for r in refs:
        if time.time() - T0 > BUDGET * 0.85 and r["face_id"] not in cache: open(".more", "w").write("1"); continue
        if r["face_id"] not in cache:
            e = embed(r); cache[r["face_id"]] = enc(e) if e is not None else ""
            if e is not None: newvec.append({"face_id": r["face_id"], "v": enc(e)})
        if cache[r["face_id"]]: byp[r["pid"]].append((r["face_id"], dec(cache[r["face_id"]])))
    json.dump(cache, open(cf, "w"))
    for i in range(0, len(newvec), 100): call("POST", "/api/face-worker/vec", {"rows": newvec[i:i+100]})
    people = {p: v for p, v in byp.items() if len(v) >= 2}
    print(f"refs: {sum(len(v) for v in byp.values())} faces, {len(people)} people with 2+")

    def rank(e, pool):
        sc = []
        for p, v in pool.items():
            s = sorted((float(e @ x) for _, x in v), reverse=True)[:3]; sc.append((sum(s) / len(s), p))
        sc.sort(reverse=True); return sc
    # 2. self-test: hide every 5th known face of people with 5+, rank it against the rest. t = (right, score, margin, is_hand)
    tests = []
    for p, v in people.items():
        if len(v) < 5: continue
        hold = set(range(0, len(v), 5)); pool = {q: ([f for i, f in enumerate(w) if not (q == p and i in hold)]) for q, w in people.items()}
        for i in hold:
            sc = rank(v[i][1], pool); tests.append((sc[0][1] == p, sc[0][0], sc[0][0] - (sc[1][0] if len(sc) > 1 else 0), v[i][0] in hand))
    print(f"self-test faces: {len(tests)} ({sum(t[3] for t in tests)} hand-labelled)")
    for label, tt in (("ALL known", tests), ("HAND-labelled only", [t for t in tests if t[3]])):
        for thr in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
            for mg in (0.05, 0.1, 0.15):
                sl = [t for t in tt if t[1] >= thr and t[2] >= mg]
                if sl: print("%s thr %.2f margin %.2f  decided %d (%.0f%% of %d)  correct %.3f" % (label, thr, mg, len(sl), 100*len(sl)/len(tt), len(tt), sum(t[0] for t in sl)/len(sl)))
    sel = [t for t in tests if t[1] >= cfg["thr"] and t[2] >= cfg["margin"]]
    acc = (sum(t[0] for t in sel) / len(sel)) if len(sel) >= 50 else None
    # 3. review rows
    # the skip list belongs to the bar it was made at (lowering the bar must rescore)
    sf = os.path.join(CACHE, "seen_%s_%s.json" % (cfg["thr"], cfg["margin"])); seen = set(json.load(open(sf))) if os.path.exists(sf) else set()
    allrows = paged("/api/face-worker/work", step=300, cap=50000)
    cands = sorted([r for r in allrows if r["rid"] not in seen], key=lambda r: (r.get("item_id") or "", r["rid"])); rows = cands[:MAXROWS]; cut = False   # rows scored before (not decided) are skipped, so each run reaches new ones
    print(f"review rows: {len(allrows)} waiting, {len(allrows) - len(rows)} skipped or beyond this run")
    out = []; stat = collections.Counter()
    for r in rows:
        if time.time() - T0 > BUDGET * 0.45 and not RESCORE_ALL: cut = True; break   # the rest of the run is for the photo scan
        if time.time() - T0 > BUDGET * 0.85: cut = True; break
        e = embed(r)
        if e is None: stat["no_face"] += 1; seen.add(r["rid"]); continue
        sc = rank(e, people)
        if not sc: continue
        best, margin = sc[0], sc[0][0] - (sc[1][0] if len(sc) > 1 else 0)
        if best[0] < cfg["thr"] or margin < cfg["margin"]: seen.add(r["rid"])   # cannot pass the current score/lead: do not score it again every run
        out.append({"rid": r["rid"], "action": "yes" if best[1] == r["pid"] else "move", "to_pid": best[1], "score": round(best[0], 4), "margin": round(margin, 4)})
        stat["scored"] += 1
    json.dump(sorted(seen), open(sf, "w"))
    if cut or len(cands) > MAXROWS: open(".more", "w").write("1")   # review rows left for this bar: start the next run right away
    res = {"applied": 0, "dry": 0, "skipped": 0}
    for i in range(0, len(out), 100):
        d = call("POST", "/api/face-worker/decide", {"rows": out[i:i+100]})
        for k in res: res[k] += d.get(k, 0)
    print("rows", dict(stat), "decisions", res)
    # 4. photo scan: photos with no face on file. Find faces, match each to the people, send back (the app names a face only above the score and lead,
    #    otherwise it becomes a Yes/No suggestion, or stays an unnamed box)
    sc = {"photos": 0, "faces": 0, "todo": None, "done": False}
    while time.time() - T0 < BUDGET:
        feed = call("GET", "/api/face-worker/scan?limit=12"); sc["todo"] = feed.get("todo")
        if not feed.get("rows"): sc["done"] = True; break
        batch = []
        for r in feed["rows"]:
            if time.time() - T0 > BUDGET: break
            im = image(r["item_id"]); fl = []
            if im is not None:
                H, W = im.shape[:2]
                found = [f for f in detect(r["item_id"]) if float(f.det_score) >= 0.6 and min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) >= 40]
                for i, f in enumerate(sorted(found, key=lambda f: f.bbox[0])):
                    rk = rank(f.normed_embedding.astype(np.float32), people) if people else []
                    fl.append({"idx": i, "bbox": [float(x) for x in f.bbox], "img_w": W, "img_h": H, "quality": float(f.det_score), "v": enc(f.normed_embedding),
                               "pid": rk[0][1] if rk else None, "score": round(rk[0][0], 4) if rk else 0, "margin": round(rk[0][0] - (rk[1][0] if len(rk) > 1 else 0), 4) if rk else 0})
            batch.append({"item_id": r["item_id"], "faces": fl}); sc["photos"] += 1; sc["faces"] += len(fl)
        if batch: call("POST", "/api/face-worker/scanned", {"items": batch})
    print("photo scan", sc)
    if not sc["done"] and sc["todo"]: open(".more", "w").write("1")   # ran out of time with photos left: start the next run right away
    tab = []
    for label, tt in (("A", tests), ("H", [t for t in tests if t[3]])):
        for thr in (0.4, 0.5, 0.6):
            for mg in (0.05, 0.1):
                sl = [t for t in tt if t[1] >= thr and t[2] >= mg]
                tab.append("%s%d.%d/%d:%d/%d=%.3f" % (label, round(thr * 10), round(mg * 100), len(tt), len(sl), len(tt), sum(t[0] for t in sl) / len(sl)) if sl else "%s%d.%d/%d:0" % (label, round(thr * 10), round(mg * 100), len(tt)))
    call("POST", "/api/face-worker/heartbeat", {"ok": True, "n": len(out), "acc": acc, "ntest": len(sel), "thr": cfg["thr"], "margin": cfg["margin"], "msg": "rows %s waiting %d | refs %d tests %d d%d scan %d/%d dl %.1fs det %.1fs/%d | " % (dict(stat), len(allrows), sum(len(v) for v in byp.values()), len(tests), res["dry"], sc["photos"], sc["todo"] or 0, TM["dl"], TM["det"], TM["n"]) + " ".join(tab)})

if __name__ == "__main__":
    try: main()
    except Exception as ex:
        try: call("POST", "/api/face-worker/heartbeat", {"ok": False, "msg": f"{type(ex).__name__}: {ex}"[:280]})
        except Exception: pass
        raise
