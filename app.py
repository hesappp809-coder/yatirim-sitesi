# Kurulum:  pip install fastapi uvicorn yfinance numpy pandas
# Çalıştır: uvicorn app:app --reload   ->  http://127.0.0.1:8000
import time
import numpy as np
import yfinance as yf
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

ASSETS = {
    "Bitcoin": "BTC-USD", "Ethereum": "ETH-USD",
    "Altın (ons)": "GC=F", "Gümüş": "SI=F",
    "USD/TRY": "USDTRY=X", "EUR/TRY": "EURTRY=X",
    "BIST 100": "XU100.IS", "THYAO": "THYAO.IS",
    "S&P 500": "^GSPC", "Apple": "AAPL", "Nvidia": "NVDA",
}
app = FastAPI()
_cache = {}  # ticker -> (zaman, fiyat serisi); API'yi yormamak için 15 dk önbellek


def prices(ticker):
    t, s = _cache.get(ticker, (0, None))
    if s is None or time.time() - t > 900:
        s = yf.Ticker(ticker).history(period="5y")["Close"].dropna()
        _cache[ticker] = (time.time(), s)
    return s


def simulate(s, amount, months, n=5000):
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


@app.get("/api/analyze")
def analyze(amount: float = 10000, months: int = 12):
    out = []
    for name, tk in ASSETS.items():
        try:
            out.append({"name": name, **simulate(prices(tk), amount, months)})
        except Exception:
            continue  # veri alınamayan varlığı atla
    out.sort(key=lambda x: -x["prob_profit"])
    return {"asof": time.strftime("%Y-%m-%d %H:%M"), "results": out}


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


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
.rng{display:flex;justify-content:space-between;margin-top:14px;font-size:14px;color:#4B5A54}
.rng b{display:block;color:#12211B}
.note{margin:12px 0 0;font-size:13px;color:#4B5A54}
.steps{margin-top:48px;display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:24px}
.steps b{font-size:18px}.steps p{margin:6px 0 0;line-height:1.5;color:#4B5A54}
.warn{margin-top:40px;padding:16px 20px;border-radius:12px;background:#FFF4E5;color:#7A3E00;font-size:14px;line-height:1.5}
.msg{color:#4B5A54;padding:24px 0}
@media(max-width:600px){h1{font-size:34px}}
</style></head><body><div class="wrap">
<nav><div style="display:flex;align-items:center;gap:10px">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#0F7B5F" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 17l5-6 4 4 8-9"/><path d="M15 6h5v5"/></svg>
<span class="sg" style="font-weight:700;font-size:22px">Olasılık</span></div>
<div><a href="#nasil">Nasıl çalışır?</a><a href="#uyari">Yasal uyarı</a></div></nav>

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

<div class="warn" id="uyari">Bu site yatırım tavsiyesi vermez. Olasılıklar geçmiş verilerden simülasyonla üretilir ve geleceği garanti etmez. Tutar, varlığın kendi para biriminde hesaplanır. Yatırım kararını vermeden önce bir uzmana danış.</div>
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
    const best=[...d.results].sort((a,b)=>b.median-a.median)[0];
    const label=months<12?`${months} ay`:`${months/12} yıl`;
    out.innerHTML=`<div class="head"><h2 class="sg">${fmt(amount)} TL, ${label} için sonuçlar</h2>
      <div class="live"><i></i>Canlı veri · son güncelleme ${d.asof}</div></div>
      ${best?`<div class="best">Ortanca senaryoda en çok kazandıran: <b>${best.name}</b> · ${sg(best.median,amount)} (${pc(best.median,amount)})</div>`:''}
      <div class="grid">`+d.results.map(r=>{
        const col=r.prob_profit>=60?'#0F7B5F':'#B45309';
        return `<div class="card"><div class="top"><b>${r.name}</b><span class="risk">Risk: ${riskOf(r.vol)}</span></div>
        <div class="big sg">%${r.prob_profit.toFixed(0)} <small>kâr ihtimali</small></div>
        <div class="bar"><i style="width:${r.prob_profit}%;background:${col}"></i></div>
        <div class="gain" style="color:${clr(r.median,amount)}">Olası kazanç: ${sg(r.median,amount)} (${pc(r.median,amount)})</div>
        <div class="rng"><span>Kötü (%5)<b style="color:${clr(r.p5,amount)}">${sg(r.p5,amount)}</b></span><span>Orta<b style="color:${clr(r.median,amount)}">${sg(r.median,amount)}</b></span><span>İyi (%95)<b style="color:${clr(r.p95,amount)}">${sg(r.p95,amount)}</b></span></div></div>`}).join('')+
      `</div><p class="note">Kazanç ve zarar tutarları, yatırdığın tutara göre simülasyon sonuçlarıdır. Kötü = en kötü %5 senaryo · Orta = ortanca senaryo · İyi = en iyi %5 senaryo. Garanti değildir.</p>`;
  }catch(err){out.innerHTML='<p class="msg">Veri alınamadı, biraz sonra tekrar dene.</p>'}
  go.disabled=false;
};
</script></body></html>"""
