# Kurulum:  pip install fastapi uvicorn yfinance numpy pandas
# Çalıştır: python -m uvicorn app:app --reload   ->  http://127.0.0.1:8000
import html
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

# Sitenin altında görünen kişi bilgileri: buraya kendi adını soyadını yaz.
OWNER_NAME = "Muhammed Yılmaz"
INSTAGRAM_URL = "https://www.instagram.com/muuhammedylmazzz/"
INSTAGRAM_HANDLE = "@muuhammedylmazzz"

# TL mevduat canlı veri değildir, sabit varsayımdır. Kendi bankanın yıllık net oranını yaz.
DEPOSIT_RATE = 0.35
DEP = f"TL mevduat (%{round(DEPOSIT_RATE * 100)} varsayım)"

# ad: (yahoo kodu, para birimi, kategori)
# USD: dolar bazlı, TL'ye çevrilir · GRAM: ons altından gram TL'ye çevrilir · TRY: zaten TL
ASSETS = {
    "Bitcoin": ("BTC-USD", "USD", "Kripto"), "Ethereum": ("ETH-USD", "USD", "Kripto"),
    "Solana": ("SOL-USD", "USD", "Kripto"), "XRP": ("XRP-USD", "USD", "Kripto"),
    "BNB": ("BNB-USD", "USD", "Kripto"),
    "Gram altın": ("GC=F", "GRAM", "Altın ve emtia"), "Altın (ons)": ("GC=F", "USD", "Altın ve emtia"),
    "Gümüş": ("SI=F", "USD", "Altın ve emtia"), "Platin": ("PL=F", "USD", "Altın ve emtia"),
    "Bakır": ("HG=F", "USD", "Altın ve emtia"), "Ham petrol": ("CL=F", "USD", "Altın ve emtia"),
    "USD/TRY": ("USDTRY=X", "TRY", "Döviz"), "EUR/TRY": ("EURTRY=X", "TRY", "Döviz"),
    "GBP/TRY": ("GBPTRY=X", "TRY", "Döviz"),
    "BIST 100": ("XU100.IS", "TRY", "Türk hissesi"), "THYAO": ("THYAO.IS", "TRY", "Türk hissesi"),
    "ASELSAN": ("ASELS.IS", "TRY", "Türk hissesi"), "Garanti BBVA": ("GARAN.IS", "TRY", "Türk hissesi"),
    "BİM": ("BIMAS.IS", "TRY", "Türk hissesi"), "Koç Holding": ("KCHOL.IS", "TRY", "Türk hissesi"),
    "Ereğli Demir Çelik": ("EREGL.IS", "TRY", "Türk hissesi"), "Tüpraş": ("TUPRS.IS", "TRY", "Türk hissesi"),
    "S&P 500": ("^GSPC", "USD", "Yabancı hisse"), "Nasdaq 100 (QQQ)": ("QQQ", "USD", "Yabancı hisse"),
    "Apple": ("AAPL", "USD", "Yabancı hisse"), "Nvidia": ("NVDA", "USD", "Yabancı hisse"),
    "Microsoft": ("MSFT", "USD", "Yabancı hisse"), "Tesla": ("TSLA", "USD", "Yabancı hisse"),
    "Amazon": ("AMZN", "USD", "Yabancı hisse"),
}
app = FastAPI()
_cache = {}  # ticker -> (zaman, fiyat serisi); API'yi yormamak için 15 dk önbellek


def raw(ticker):
    t, s = _cache.get(ticker, (0, None))
    if s is None or time.time() - t > 900:
        s = yf.Ticker(ticker).history(period="5y")["Close"].dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        s = s[~s.index.duplicated(keep="last")]
        _cache[ticker] = (time.time(), s)
    return s


def _safe(ticker):
    try:
        raw(ticker)
    except Exception:
        pass


def prefetch():
    tickers = {v[0] for v in ASSETS.values()} | {"USDTRY=X"}
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(_safe, tickers))


def tl_series(name):
    ticker, ccy, _ = ASSETS[name]
    s = raw(ticker)
    if ccy in ("USD", "GRAM"):
        fx = raw("USDTRY=X").reindex(s.index, method="ffill")
        s = (s * fx).dropna()
        if ccy == "GRAM":
            s = s / 31.1035  # 1 ons = 31,1035 gram
    return s


def simulate(s, amount, months, n=3000):
    r = np.diff(np.log(s.values))                    # günlük log getiriler
    per_year = len(s) / 5                            # yılda yaklaşık gözlem sayısı
    h = max(1, int(months / 12 * per_year))          # vade (gözlem sayısı)
    paths = np.random.choice(r, size=(n, h)).sum(axis=1)   # bootstrap
    final = amount * np.exp(paths)
    return {
        "prob_profit": float((final > amount).mean() * 100),
        "p5": float(np.percentile(final, 5)),
        "median": float(np.median(final)),
        "p95": float(np.percentile(final, 95)),
        "vol": float(r.std() * np.sqrt(per_year) * 100),
        "last": float(s.iloc[-1]),
    }


def deposit_result(amount, months):
    v = amount * (1 + DEPOSIT_RATE) ** (months / 12)
    return {"name": DEP, "cat": "Mevduat", "prob_profit": 100.0, "p5": v, "median": v,
            "p95": v, "vol": 0.0, "last": 0.0}


def stats(final, amount):
    p5, med, p95 = np.percentile(final, [5, 50, 95])
    return {"p5": float(p5), "median": float(med), "p95": float(p95),
            "prob_profit": float((final > amount).mean() * 100)}


def score(st, amount):
    # kazanç / olası kayıp oranı: yüksek kazanç, düşük zarar -> yüksek puan
    return (st["median"] - amount) / max(amount - st["p5"], 0.05 * amount)


PROFILES = [
    ("temkinli", "Temkinli", "Kötü senaryoda bile kaybın küçük kalsın diye"),
    ("dengeli", "Dengeli", "Kazanç ile olası zarar arasında denge"),
    ("atak", "Atak", "Daha yüksek kazanç peşinde, daha çok risk"),
]


def recommend(amount, months, n=2000, tries=4000):
    cols = {}
    for name in ASSETS:
        try:
            cols[name] = np.log(tl_series(name)).resample("W").last()
        except Exception:
            continue
    df = pd.DataFrame(cols)
    df = df.loc[:, df.isna().mean() < 0.2].ffill().dropna()
    R = df.diff().dropna()
    R[DEP] = np.log(1 + DEPOSIT_RATE) / 52.18        # mevduat: sabit haftalık getiri
    names = list(R.columns)
    A = len(names)
    dep_i = names.index(DEP)
    if A < 3 or len(R) < 20:
        return None
    h = max(1, round(months * 4.345))                # vade (hafta)
    rng = np.random.default_rng(42)
    Rv = R.values
    growth = np.empty((n, A))
    for a in range(0, n, 250):                       # belleği korumak için parça parça
        idx = rng.integers(0, len(Rv), size=(min(250, n - a), h))
        growth[a:a + 250] = np.exp(Rv[idx].sum(axis=1))

    singles = []
    for i in range(A):
        st = stats(amount * growth[:, i], amount)
        singles.append((score(st, amount), i, st))
    singles.sort(key=lambda x: -x[0])

    best = {}
    for _ in range(tries):
        k = int(rng.integers(2, min(5, A) + 1))
        ids = rng.choice(A, size=k, replace=False)
        if dep_i not in ids and rng.random() < 0.4:
            ids[int(rng.integers(k))] = dep_i
        units = rng.multinomial(10 - k, np.ones(k) / k) + 1   # 10'luk dilimler
        st = stats(amount * (growth[:, ids] @ (units / 10)), amount)
        cand = (ids, units, st)
        sc = score(st, amount)
        if "dengeli" not in best or sc > best["dengeli"][0]:
            best["dengeli"] = (sc, cand)
        if st["median"] > amount and ("temkinli" not in best or st["p5"] > best["temkinli"][0]):
            best["temkinli"] = (st["p5"], cand)          # en iyi kötü senaryo
        if st["p5"] >= 0.6 * amount and st["median"] > amount and ("atak" not in best or st["p95"] > best["atak"][0]):
            best["atak"] = (st["p95"], cand)             # en yüksek üst senaryo

    cats = {n_: v[2] for n_, v in ASSETS.items()}
    profiles = []
    for key, title, desc in PROFILES:
        _, (ids, units, st) = best.get(key, best["dengeli"])
        profiles.append({
            "key": key, "title": title, "desc": desc,
            "parts": [{"name": names[j], "pct": int(u * 10), "tl": float(amount * u / 10)}
                      for j, u in sorted(zip(ids, units), key=lambda x: -x[1])],
            **st,
        })
    top = [{"name": names[i], "cat": cats.get(names[i], "Mevduat"), **st}
           for _, i, st in singles[:5]]
    return {"profiles": profiles, "singles": top}


@app.get("/api/analyze")
def analyze(amount: float = 10000, months: int = 12):
    prefetch()
    out = [deposit_result(amount, months)]
    for name, (_, _, cat) in ASSETS.items():
        try:
            out.append({"name": name, "cat": cat, **simulate(tl_series(name), amount, months)})
        except Exception:
            continue  # veri alınamayan varlığı atla
    out.sort(key=lambda x: -x["prob_profit"])
    try:
        reco = recommend(amount, months)
    except Exception:
        reco = None
    return {"asof": time.strftime("%Y-%m-%d %H:%M"), "results": out, "reco": reco}


@app.get("/", response_class=HTMLResponse)
def home():
    return (PAGE.replace("{{OWNER}}", html.escape(OWNER_NAME))
                .replace("{{IG_URL}}", html.escape(INSTAGRAM_URL, quote=True))
                .replace("{{IG_HANDLE}}", html.escape(INSTAGRAM_HANDLE)))


PAGE = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Olasılık | Yatırım Simülatörü</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Inter,system-ui,sans-serif;background:#F6F7F5;color:#12211B}
.wrap{max-width:1120px;margin:0 auto;padding:0 24px 56px}
.sg{font-family:'Space Grotesk',sans-serif}
nav{display:flex;align-items:center;justify-content:space-between;padding:24px 0;flex-wrap:wrap;gap:12px}
nav a{color:#4B5A54;text-decoration:none;font-size:15px;margin-left:24px}
h1{margin:0;font-size:48px;line-height:1.1;letter-spacing:-.02em;max-width:760px}
.sub{font-size:18px;line-height:1.5;color:#4B5A54;max-width:760px;margin:16px 0 32px}
.panel{background:#fff;border:1px solid #DDE3DF;border-radius:16px;padding:24px;display:flex;flex-wrap:wrap;gap:24px;align-items:flex-end}
.f{display:flex;flex-direction:column;gap:8px}
label,.lbl{font-size:14px;font-weight:600}
.amt{display:flex;align-items:center;border:1px solid #B8C2BC;border-radius:10px;padding:0 14px;height:48px}
.amt input{border:0;outline:0;background:transparent;font:600 18px Inter,sans-serif;width:100%;color:#12211B}
.amt span{color:#4B5A54;font-weight:600}
.dur{display:flex;gap:8px;flex-wrap:wrap}
.dur button{min-height:48px;padding:0 16px;border-radius:10px;border:1px solid #B8C2BC;background:#fff;font:500 15px Inter,sans-serif;color:#12211B;cursor:pointer}
.dur button[aria-pressed=true]{background:#12211B;border-color:#12211B;color:#fff;font-weight:600}
.go{min-height:48px;padding:0 28px;border-radius:10px;border:0;background:#0F7B5F;color:#fff;font:600 16px Inter,sans-serif;cursor:pointer}
.go:disabled{opacity:.6;cursor:wait}
.head{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin:40px 0 16px}
.head h2{margin:0;font-size:26px}
.live{display:flex;align-items:center;gap:8px;font-size:14px;color:#4B5A54}
.live i{width:8px;height:8px;border-radius:50%;background:#0F7B5F;display:inline-block}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}
.card{background:#fff;border:1px solid #DDE3DF;border-radius:14px;padding:20px}
.top{display:flex;justify-content:space-between;align-items:baseline}
.top b{font-size:17px}.risk{font-size:13px;color:#4B5A54}
.big{margin-top:14px;font-size:34px;font-weight:700}
.big small{font-size:14px;font-weight:500;color:#4B5A54;font-family:Inter,sans-serif}
.bar{height:8px;border-radius:4px;background:#E7ECE9;margin-top:8px;overflow:hidden}
.bar i{display:block;height:100%}
.gain{margin-top:14px;font-size:15px;font-weight:600}
.best{margin-top:16px;padding:14px 18px;border-radius:12px;background:#E6F4EE;color:#0B5C46;font-size:15px;line-height:1.5}
.reco{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin-top:16px}
.rc{background:#fff;border:2px solid #0F7B5F;border-radius:14px;padding:20px;line-height:1.5}
.tag{font-size:13px;font-weight:600;color:#0B5C46;display:block;margin-bottom:6px}
.rc ul{margin:8px 0;padding-left:20px;line-height:1.8}
.rc .big{margin-top:6px}
.rn{font-size:13px;color:#4B5A54;margin-top:10px}
.rng{display:flex;justify-content:space-between;margin-top:14px;font-size:14px;color:#4B5A54}
.rng b{display:block;color:#12211B}
.note{margin:12px 0 0;font-size:13px;color:#4B5A54}
.steps{margin-top:48px;display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:24px}
.steps b{font-size:18px}.steps p{margin:6px 0 0;line-height:1.5;color:#4B5A54}
.warn{margin-top:40px;padding:16px 20px;border-radius:12px;background:#FFF4E5;color:#7A3E00;font-size:14px;line-height:1.5}
.msg{color:#4B5A54;padding:24px 0}
nav a.ig{margin-left:0;background:#0F7B5F;color:#fff;font-weight:600;padding:10px 16px;border-radius:999px}
.foot{margin-top:32px;padding-top:20px;border-top:1px solid #DDE3DF;font-size:15px;color:#4B5A54;display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center}
.foot a{color:#0B5C46;font-weight:600}
@media(max-width:600px){h1{font-size:34px}}
</style></head><body><div class="wrap">
<nav><div style="display:flex;align-items:center;gap:10px">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#0F7B5F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 17l5-6 4 4 8-9"/><path d="M15 6h5v5"/></svg>
<span class="sg" style="font-weight:700;font-size:22px">Olasılık</span></div>
<div><a href="#nasil">Nasıl çalışır?</a><a href="#uyari">Yasal uyarı</a></div>
<a class="ig" href="{{IG_URL}}" target="_blank" rel="noopener noreferrer">Instagram {{IG_HANDLE}}</a></nav>

<div style="padding-top:40px"><h1 class="sg">Paranı ne kadar süre, nereye yatırırsan ne olabilir?</h1>
<p class="sub">Tutarı ve süreyi seç. Canlı piyasa verisiyle geçmişe bakarak her yatırımın kâr ve zarar ihtimalini gösterelim.</p></div>

<form class="panel" id="f">
<div class="f" style="flex:1 1 220px"><label for="amount">Yatıracağın tutar</label>
<div class="amt"><input id="amount" inputmode="numeric" value="10.000"><span>TL</span></div></div>
<div class="f" style="flex:2 1 380px"><span class="lbl">Ne kadar süre?</span>
<div class="dur" id="dur">
<button type="button" data-m="1" aria-pressed="false">1 ay</button>
<button type="button" data-m="6" aria-pressed="false">6 ay</button>
<button type="button" data-m="12" aria-pressed="true">1 yıl</button>
<button type="button" data-m="36" aria-pressed="false">3 yıl</button>
<button type="button" data-m="60" aria-pressed="false">5 yıl</button></div></div>
<button class="go" id="go">Hesapla</button>
</form>

<div id="out"><p class="msg">Tutarı ve süreyi seçip Hesapla'ya bas.</p></div>

<div class="steps" id="nasil">
<div><b class="sg">1. Canlı veri</b><p>Kripto, altın, döviz ve hisse fiyatları anlık çekilir.</p></div>
<div><b class="sg">2. Binlerce senaryo</b><p>Son 5 yılın hareketlerinden seçtiğin süre için 5.000 olası yol üretilir.</p></div>
<div><b class="sg">3. Net sonuç</b><p>Kâr ihtimali ve olası değer aralığı yan yana görünür.</p></div></div>

<div class="warn" id="uyari">Bu site yatırım tavsiyesi vermez. Olasılıklar geçmiş verilerden simülasyonla üretilir ve geleceği garanti etmez. Dolar bazlı varlıklar TL'ye çevrilerek hesaplanır. TL mevduat getirisi sabit bir varsayımdır. Yatırım kararını vermeden önce bir uzmana danış.</div>
<footer class="foot"><span>Hazırlayan: <b style="color:#12211B">{{OWNER}}</b></span><a href="{{IG_URL}}" target="_blank" rel="noopener noreferrer">Instagram: {{IG_HANDLE}}</a></footer>
</div>
<script>
let months=12;
const fmt=n=>Math.round(n).toLocaleString('tr-TR');
const sg=(v,a)=>{const d=v-a;return (d>=0?'+':'−')+fmt(Math.abs(d))+' TL'};
const pc=(v,a)=>{const p=(v-a)/a*100;return (p>=0?'+':'−')+'%'+Math.abs(p).toFixed(0)};
const clr=(v,a)=>v>=a?'#0F7B5F':'#B42318';
const riskOf=v=>v<12?'düşük':v<25?'orta':v<40?'yüksek':'çok yüksek';
document.getElementById('dur').onclick=e=>{
  const b=e.target.closest('button');if(!b)return;
  months=+b.dataset.m;
  document.querySelectorAll('#dur button').forEach(x=>x.setAttribute('aria-pressed',x===b));
};
const amountEl=document.getElementById('amount');
amountEl.oninput=()=>{const n=amountEl.value.replace(/\\D/g,'');amountEl.value=n?(+n).toLocaleString('tr-TR'):''};
document.getElementById('f').onsubmit=async e=>{
  e.preventDefault();
  const amount=+amountEl.value.replace(/\\D/g,'')||0;
  const out=document.getElementById('out'),go=document.getElementById('go');
  if(amount<=0){out.innerHTML='<p class="msg">Lütfen geçerli bir tutar gir.</p>';return}
  go.disabled=true;out.innerHTML='<p class="msg">Canlı veri çekiliyor...</p>';
  try{
    const d=await (await fetch(`/api/analyze?amount=${amount}&months=${months}`)).json();
    const reco=d.reco;
    const best=[...d.results].sort((a,b)=>b.median-a.median)[0];
    const label=months<12?`${months} ay`:`${months/12} yıl`;
    out.innerHTML=`<div class="head"><h2 class="sg">${fmt(amount)} TL, ${label} için sonuçlar</h2>
      <div class="live"><i></i>Canlı veri · son güncelleme ${d.asof}</div></div>
      ${best?`<div class="best">Ortanca senaryoda en çok kazandıran: <b>${best.name}</b> · ${sg(best.median,amount)} (${pc(best.median,amount)})</div>`:''}
      ${reco?`<h3 class="sg" style="margin:24px 0 0;font-size:20px">Simülasyona göre öne çıkan dağılımlar</h3><div class="reco">`+
        reco.profiles.map(p=>`<div class="rc"><span class="tag">${p.title}</span><div class="rn" style="margin:0 0 6px">${p.desc}</div>
          <ul>${p.parts.map(x=>`<li><b>%${x.pct} ${x.name}</b> · ${fmt(x.tl)} TL</li>`).join('')}</ul>
          <div style="color:${clr(p.median,amount)};font-weight:600">Olası kazanç: ${sg(p.median,amount)} (${pc(p.median,amount)})</div>
          <div class="rn">Kötü senaryo: ${sg(p.p5,amount)} · İyi senaryo: ${sg(p.p95,amount)} · Kâr ihtimali %${p.prob_profit.toFixed(0)}</div></div>`).join('')+
        `</div><h3 class="sg" style="margin:28px 0 0;font-size:20px">Tek yere yatırırsan en iyi 5</h3><div class="reco">`+
        reco.singles.map((x,i)=>`<div class="rc" style="border-width:1px"><span class="tag">${i+1}. ${x.cat}</span><b class="sg" style="font-size:20px">${x.name}</b>
          <div style="color:${clr(x.median,amount)};font-weight:600">Olası kazanç: ${sg(x.median,amount)} (${pc(x.median,amount)})</div>
          <div class="rn">Kötü senaryo: ${sg(x.p5,amount)} · Kâr ihtimali %${x.prob_profit.toFixed(0)}</div></div>`).join('')+
        `</div><p class="note">Bu dağılımlar geçmiş verilerden simülasyonla bulunur, yatırım tavsiyesi değildir ve gelecekte aynı sonucu vermeyebilir. TL mevduat canlı veri değil, sabit bir varsayımdır.</p>`:''}
      <div class="grid">`+d.results.map(r=>{
        const col=r.prob_profit>=60?'#0F7B5F':'#B45309';
        return `<div class="card"><div class="top"><b>${r.name}</b><span class="risk">${r.cat} · Risk: ${riskOf(r.vol)}</span></div>
        <div class="big sg">%${r.prob_profit.toFixed(0)} <small>kâr ihtimali</small></div>
        <div class="bar"><i style="width:${r.prob_profit}%;background:${col}"></i></div>
        <div class="gain" style="color:${clr(r.median,amount)}">Olası kazanç: ${sg(r.median,amount)} (${pc(r.median,amount)})</div>
        <div class="rng"><span>Kötü (%5)<b style="color:${clr(r.p5,amount)}">${sg(r.p5,amount)}</b></span><span>Orta<b style="color:${clr(r.median,amount)}">${sg(r.median,amount)}</b></span><span>İyi (%95)<b style="color:${clr(r.p95,amount)}">${sg(r.p95,amount)}</b></span></div></div>`}).join('')+
      `</div><p class="note">Kazanç ve zarar tutarları, yatırdığın tutara göre simülasyon sonuçlarıdır. Kötü = en kötü %5 senaryo · Orta = ortanca senaryo · İyi = en iyi %5 senaryo. Garanti değildir.</p>`;
  }catch(err){out.innerHTML='<p class="msg">Veri alınamadı, biraz sonra tekrar dene.</p>'}
  go.disabled=false;
};
</script></body></html>"""
