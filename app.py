#!/usr/bin/env python3
"""مولّد الفيديو — خدمة ويب بسيطة (واجهة موبايل + طابور + تنفيذ على Wan المفتوح).

المتغيرات المطلوبة في البيئة:
  HF_TOKEN   توكن Hugging Face (على Render، مش في الكود)
  PASSCODE   (اختياري) كود دخول بسيط للواجهة

المسارات:
  GET  /                     واجهة التوليد
  GET  /jobs                 صفحة الطلبات
  POST /api/jobs             إنشاء طلب (multipart: image?, prompt, duration, size)
  GET  /api/jobs             قائمة الطلبات (JSON)
  GET  /api/jobs/<id>        حالة طلب
  GET  /files/<id>.mp4       المقطع الجاهز
  GET  /health               فحص
"""
import json
import os
import queue
import shutil
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "outputs")
IN = os.path.join(BASE, "inputs")
os.makedirs(OUT, exist_ok=True)
os.makedirs(IN, exist_ok=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
PASSCODE = os.environ.get("PASSCODE", "").strip()
GH_TOKEN = os.environ.get("GH_TOKEN", "").strip()
GH_REPO = os.environ.get("GH_REPO", "sahra-calls-eg/video-generator").strip()
GH_BRANCH = os.environ.get("GH_BRANCH", "main").strip()
STATE_PATH = "state/jobs.json"
CLIP_DIR = "state/clips"

SPACES = ["AlekseyCalvin/FastWan2.2_5B_TI2V", "zerogpu-aoti/wan2-2-fp8da-aoti-faster"]
IMAGE_SPACE = "black-forest-labs/FLUX.1-schnell"
SIZES = {
    "portrait": (480, 832, "طولي 9:16 (480×832)"),
    "landscape": (832, 480, "عرضي 16:9 (832×480)"),
    "square": (512, 512, "مربع (512×512)"),
}
NEGATIVE = ("blurry, static, text, subtitles, watermark, logo, zoom, camera movement, "
            "distorted, deformed, extra fingers, warping")

JOBS = {}
ORDER = []
LOCK = threading.Lock()
Q = queue.Queue()



def gh_get(path):
    """يرجّع (bytes, sha) من الريبو أو (None, None)."""
    if not (GH_TOKEN and GH_REPO):
        return None, None
    import urllib.request
    url = f"https://api.github.com/repos/{GH_REPO}/contents/{path}?ref={GH_BRANCH}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {GH_TOKEN}",
                                              "Accept": "application/vnd.github+json",
                                              "User-Agent": "video-generator"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read())
        import base64
        return base64.b64decode(d.get("content", "")), d.get("sha")
    except Exception:
        return None, None


def gh_put(path, data, message):
    if not (GH_TOKEN and GH_REPO):
        return False
    import base64, urllib.request
    _, sha = gh_get(path)
    url = f"https://api.github.com/repos/{GH_REPO}/contents/{path}"
    body = {"message": message, "branch": GH_BRANCH,
            "content": base64.b64encode(data).decode()}
    if sha:
        body["sha"] = sha
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="PUT",
                                 headers={"Authorization": f"Bearer {GH_TOKEN}",
                                          "Accept": "application/vnd.github+json",
                                          "Content-Type": "application/json",
                                          "User-Agent": "video-generator"})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return 200 <= r.status < 300
    except Exception as e:
        print("gh_put failed:", str(e)[:120], flush=True)
        return False


def load_state():
    raw, _ = gh_get(STATE_PATH)
    if not raw:
        return
    try:
        data = json.loads(raw)
    except Exception:
        return
    with LOCK:
        for j in data.get("jobs", []):
            if j.get("id"):
                JOBS[j["id"]] = j
                ORDER.append(j["id"])
    for jid in list(ORDER):
        j = JOBS.get(jid) or {}
        if j.get("status") in ("queued", "running", "submitted", "waiting_gpu"):
            upd(jid, status="queued")
            Q.put(jid)


def save_state():
    with LOCK:
        data = {"jobs": [JOBS[i] for i in ORDER][-200:]}
    gh_put(STATE_PATH, json.dumps(data, ensure_ascii=False, indent=1).encode(),
           f"jobs state {time.strftime('%Y-%m-%d %H:%M:%S')}")


def save_clip(jid, path):
    if not (GH_TOKEN and GH_REPO) or not os.path.exists(path):
        return
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 40 * 1024 * 1024:
        gh_put(f"{CLIP_DIR}/{jid}.mp4", data, f"clip {jid}")


def new_job(prompt, image_path, duration, size):
    jid = uuid.uuid4().hex[:8]
    w, h, label = SIZES.get(size, SIZES["portrait"])
    with LOCK:
        JOBS[jid] = {
            "id": jid, "prompt": prompt, "image": image_path,
            "duration": float(duration), "size": label, "w": w, "h": h,
            "status": "queued", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "file": None, "error": None, "seconds": None,
        }
        ORDER.append(jid)
    Q.put(jid)
    threading.Thread(target=save_state, daemon=True).start()
    return jid


def upd(jid, **kw):
    with LOCK:
        if jid in JOBS:
            JOBS[jid].update(kw)


def snapshot(jid=None):
    with LOCK:
        if jid:
            j = JOBS.get(jid)
            return dict(j) if j else None
        return [dict(JOBS[i]) for i in reversed(ORDER)]


def text_to_image(prompt):
    from gradio_client import Client
    last = None
    for tok in ([HF_TOKEN, None] if HF_TOKEN else [None]):
        try:
            c = Client(IMAGE_SPACE, verbose=False, token=tok)
            out = c.predict(prompt=prompt, seed=0, randomize_seed=True, width=768, height=1344,
                            num_inference_steps=4, api_name="/infer")
            p = out[0] if isinstance(out, (list, tuple)) else out
            if isinstance(p, dict):
                p = p.get("path") or p.get("url")
            if p and os.path.exists(p):
                return p
        except Exception as e:
            last = e
    raise RuntimeError(str(last)[:300])


def image_to_video(img, prompt, w, h, duration):
    """يحاول بالتوكن الأول، ولو الحصة خلصت يجرّب من غير توكن (حصة الزوّار المجانية)."""
    from gradio_client import Client, handle_file
    toks = [HF_TOKEN or None]
    if HF_TOKEN:
        toks.append(None)
    last = None
    quota_hit = False
    for tok in toks:
        for sid in SPACES:
            try:
                c = Client(sid, verbose=False, token=tok)
                info = c.view_api(print_info=False, return_format="dict")
                params = {p.get("parameter_name")
                          for p in info["named_endpoints"]["/generate_video"]["parameters"]}
                kw = {"input_image": handle_file(img), "prompt": prompt, "negative_prompt": NEGATIVE,
                      "duration_seconds": float(duration), "steps": 6, "seed": 42, "randomize_seed": True}
                if "height" in params:
                    kw.update(height=float(h), width=float(w))
                if "guidance_scale" in params:
                    kw["guidance_scale"] = 1 if "height" in params else 0
                if "guidance_scale_2" in params:
                    kw["guidance_scale_2"] = 1
                kw = {k: v for k, v in kw.items() if k in params or k == "input_image"}
                out = c.predict(api_name="/generate_video", **kw)
                p = out[0] if isinstance(out, (list, tuple)) else out
                if isinstance(p, dict):
                    p = p.get("path") or p.get("url")
                if p and os.path.exists(p):
                    return p
            except Exception as e:
                last = e
                if "quota" in str(e).lower():
                    quota_hit = True
                    continue
    if quota_hit:
        raise RuntimeError("QUOTA " + str(last)[:200])
    raise RuntimeError(str(last)[:300])


def worker():
    while True:
        jid = Q.get()
        j = snapshot(jid)
        if not j:
            continue
        t0 = time.time()
        upd(jid, status="running")
        try:
            img = j.get("image")
            if not img or not os.path.exists(img):
                img = text_to_image(j["prompt"])
            raw = image_to_video(img, j["prompt"], j["w"], j["h"], j["duration"])
            dst = os.path.join(OUT, f"{jid}.mp4")
            shutil.copy(raw, dst)
            upd(jid, status="done", file=f"/files/{jid}.mp4", seconds=round(time.time() - t0, 1))
            save_clip(jid, dst)
            save_state()
        except Exception as e:
            msg = str(e)
            if msg.startswith("QUOTA"):
                upd(jid, status="waiting_gpu", error="الحصة خلصت — الطلب محفوظ وهيتنفذ لما ترجع")
                save_state()

                def retry_later(j=jid):
                    upd(j, status="queued", error=None)
                    Q.put(j)

                threading.Timer(300, retry_later).start()
            else:
                upd(jid, status="error", error=msg[:300])
                save_state()
        finally:
            Q.task_done()


threading.Thread(target=worker, daemon=True).start()

UI = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>مولّد الفيديو</title>
<style>
:root{color-scheme:dark}
body{margin:0;background:#0f1020;color:#eef;font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:560px;margin:0 auto;padding:16px}
h1{font-size:20px;margin:14px 0 6px}
p.hint{color:#9aa;font-size:13px;margin:0 0 14px}
label{display:block;font-size:13px;margin:12px 0 6px;color:#bbc}
input[type=text],input[type=password],textarea,select{width:100%;padding:12px;border-radius:12px;
border:1px solid #2b2d4a;background:#181a2e;color:#eef;font-size:15px;box-sizing:border-box}
textarea{min-height:90px;resize:vertical}
input[type=file]{width:100%;padding:10px;border:1px dashed #3a3d63;border-radius:12px;background:#141630;color:#bbc}
button{width:100%;margin-top:16px;padding:14px;border:0;border-radius:14px;font-size:17px;font-weight:700;
background:linear-gradient(135deg,#6c5ce7,#8e44ad);color:#fff}
button:disabled{opacity:.6}
a{color:#9cf}
.card{background:#161830;border:1px solid #262a4a;border-radius:14px;padding:12px;margin:10px 0;font-size:14px}
.tag{display:inline-block;padding:2px 8px;border-radius:8px;background:#252a4d;font-size:12px}
video{width:100%;border-radius:12px;margin-top:8px}
.row{display:flex;gap:10px}.row>*{flex:1}
</style></head><body><div class="wrap">
<h1>مولّد الفيديو</h1>
<p class="hint">ارفع صورة أو اكتب وصف، اختار المدة والمقاس، واضغط توليد. الطلب بيدخل طابور وبيتنفذ لما GPU يكون متاح. بدون واترمارك.</p>
<label>صورة البداية (اختياري)</label><input type="file" id="img" accept="image/*">
<label>الوصف / الحركة</label><textarea id="prompt" placeholder="مثال: اليد بتفرد الكريم بالمعلقة، كاميرا ثابتة، بدون زوم"></textarea>
<div class="row"><div><label>المدة (ثواني)</label>
<select id="dur"><option>2</option><option>3</option><option>4</option><option selected>5</option></select></div>
<div><label>المقاس</label><select id="size">
<option value="portrait" selected>طولي 9:16</option><option value="landscape">عرضي 16:9</option>
<option value="square">مربع</option></select></div></div>
<label>كود الدخول</label><input type="password" id="code" placeholder="لو مطلوب">
<button id="go">ولّد</button>
<div id="msg" class="card" style="display:none"></div>
<p style="margin-top:18px"><a href="/jobs">الطلبات والمقاطع الجاهزة ←</a></p>
</div>
<script>
const msg=document.getElementById('msg');
document.getElementById('go').onclick=async()=>{
  const b=document.getElementById('go'); b.disabled=true;
  msg.style.display='block'; msg.textContent='بيتم إرسال الطلب…';
  try{
    const f=document.getElementById('img').files[0];
    let b64='';
    if(f){ b64=await new Promise(res=>{const fr=new FileReader();fr.onload=()=>res(fr.result);fr.readAsDataURL(f);}); }
    const payload={prompt:document.getElementById('prompt').value,
      duration:document.getElementById('dur').value,
      size:document.getElementById('size').value,
      code:document.getElementById('code').value,
      image_base64:b64};
    const r=await fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload)});
    const j=await r.json();
    if(!r.ok) throw new Error(j.error||'خطأ');
    msg.innerHTML='تم تسجيل الطلب <b>'+j.id+'</b><br><a href="/jobs?id='+j.id+'">تابع حالته ←</a>';
  }catch(e){msg.textContent='فشل: '+e.message}
  b.disabled=false;
};
</script></body></html>"""

JOBS_HTML = """<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>الطلبات</title><style>
:root{color-scheme:dark}
body{margin:0;background:#0f1020;color:#eef;font-family:system-ui,-apple-system,sans-serif}
.wrap{max-width:560px;margin:0 auto;padding:16px}
h1{font-size:20px}
.card{background:#161830;border:1px solid #262a4a;border-radius:14px;padding:12px;margin:10px 0;font-size:14px}
.tag{display:inline-block;padding:2px 8px;border-radius:8px;background:#252a4d;font-size:12px}
video{width:100%;border-radius:12px;margin-top:8px}
a{color:#9cf}
.small{color:#99a;font-size:12px}
</style></head><body><div class="wrap">
<h1>الطلبات</h1><p class="small"><a href="/">← رجوع للتوليد</a></p>
<div id="list"></div>
</div><script>
const params=new URLSearchParams(location.search); const focus=params.get('id');
async function tick(){
  const r=await fetch('/api/jobs'); const d=await r.json();
  const list=document.getElementById('list');
  list.innerHTML=d.jobs.map(j=>`<div class="card">
    <b>${j.id}</b> <span class="tag">${j.status}</span>
    <div class="small">${j.size} · ${j.duration}ث · ${j.created}${j.seconds?' · '+j.seconds+'ث توليد':''}</div>
    <div>${j.prompt||''}</div>
    ${j.error?'<div class="small" style="color:#f88">'+j.error+'</div>':''}
    ${j.file?'<video controls src="'+j.file+'"></video>':''}
  </div>`).join('')||'<p class="small">مفيش طلبات لسه.</p>';
}
tick(); setInterval(tick,15000);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    server_version = "gen/1.0"

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            return self._json(200, {"ok": True, "hf_token": bool(HF_TOKEN), "persistent": bool(GH_TOKEN and GH_REPO),
             "jobs": len(ORDER), "repo": GH_REPO})
        if path == "/":
            return self._send(200, UI, "text/html; charset=utf-8")
        if path == "/jobs":
            return self._send(200, JOBS_HTML, "text/html; charset=utf-8")
        if path == "/api/jobs":
            return self._json(200, {"jobs": snapshot()[:50]})
        if path.startswith("/api/jobs/"):
            j = snapshot(path.rsplit("/", 1)[-1])
            return self._json(200 if j else 404, j or {"error": "not found"})
        if path.startswith("/files/"):
            name = path.rsplit("/", 1)[-1]
            fp = os.path.join(OUT, os.path.basename(name))
            if os.path.exists(fp):
                with open(fp, "rb") as f:
                    return self._send(200, f.read(), "video/mp4")
            jid = os.path.splitext(os.path.basename(name))[0]
            data, _ = gh_get(f"{CLIP_DIR}/{jid}.mp4")
            if data:
                os.makedirs(OUT, exist_ok=True)
                with open(fp, "wb") as f:
                    f.write(data)
                return self._send(200, data, "video/mp4")
            return self._json(404, {"error": "not found"})
        return self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/api/jobs":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            prompt = body.get("prompt")
            duration = body.get("duration")
            size = body.get("size")
            code = body.get("code")
            image_path = None
            b64 = body.get("image_base64") or ""
            if b64:
                import base64
                if "," in b64[:80]:
                    b64 = b64.split(",", 1)[1]
                data = base64.b64decode(b64)
                if data:
                    ext = ".png"
                    if data[:3] == b"\xff\xd8\xff":
                        ext = ".jpg"
                    image_path = os.path.join(IN, uuid.uuid4().hex[:8] + ext)
                    with open(image_path, "wb") as f:
                        f.write(data)
        except Exception as e:
            return self._json(400, {"error": f"طلب غير صالح: {e}"})

        if PASSCODE and (code or "").strip() != PASSCODE:
            return self._json(403, {"error": "كود الدخول غلط"})
        prompt = (prompt or "").strip()
        if not prompt and not image_path:
            return self._json(400, {"error": "اكتب وصف أو ارفع صورة"})
        try:
            duration = float(duration or 5)
        except Exception:
            duration = 5.0
        jid = new_job(prompt or "subtle natural motion, cinematic, photorealistic",
                      image_path, duration, size or "portrait")
        return self._json(200, {"id": jid, "status": "queued"})


def main():
    port = int(os.environ.get("PORT", "8080"))
    try:
        load_state()
    except Exception as e:
        print("load_state failed:", e, flush=True)
    srv = ThreadingHTTPServer(("0.0.0.0", port), H)
    print(f"listening on :{port} hf_token={bool(HF_TOKEN)}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
