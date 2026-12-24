import json
import os
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
from google import genai

# 1. ตั้งค่าเบื้องต้น
SYMBOL = "XAU/USD"
GEMINI_MODEL = "gemini-3.8-flash"
COOLDOWN_HOURS = 12  # ไม่แจ้งเตือนโซนเดิมซ้ำภายใน 12 ชั่วโมง
STATE_FILE = "alerted_zones.json"

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
TWELVE_DATA_API_KEY = os.environ["TWELVE_DATA_API_KEY"]

TH_TZ = timezone(timedelta(hours=7))


def load_alert_state(now_utc: datetime) -> dict:
    """โหลดประวัติโซนที่เคยแจ้งเตือน และลบรายการที่เก่าเกิน 24 ชั่วโมงทิ้ง"""
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        cutoff = now_utc - timedelta(hours=24)
        cleaned = {}
        for k, ts in raw.items():
            try:
                if datetime.fromisoformat(ts) >= cutoff:
                    cleaned[k] = ts
            except ValueError:
                continue
        return cleaned
    except Exception:
        return {}


def save_alert_state(state: dict):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def make_zone_id(z: dict) -> str:
    return f"{z['side']}|{z['time']}|{z['low']}-{z['high']}"


def is_in_cooldown(zone_id: str, state: dict, now_utc: datetime) -> bool:
    if zone_id not in state:
        return False
    try:
        last_sent = datetime.fromisoformat(state[zone_id])
        return (now_utc - last_sent) < timedelta(hours=COOLDOWN_HOURS)
    except ValueError:
        return False


def fetch_m15_data(symbol: str, outputsize: int = 150):
    """ดึงกราฟ M15 จาก Twelve Data และคำนวณ ATR 14 + RSI 14"""
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": "15min",
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY,
    }
    res = requests.get(url, params=params, timeout=20)
    res.raise_for_status()
    data = res.json()

    if data.get("status") != "ok" or "values" not in data:
        raise RuntimeError(f"ดึงข้อมูล {symbol} (M15) ไม่สำเร็จ: {data}")

    df = pd.DataFrame(data["values"]).iloc[::-1].reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = 100 - (100 / (1 + (gain / loss.replace(0, 1e-10))))

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return df


def find_active_zones_and_hits(df: pd.DataFrame):
    """ตรวจจับโซน OB, DZ, SZ ที่ยังไม่ถูกทำลาย และเช็กว่าราคาเข้าโซนหรือไม่"""
    df_closed = df.iloc[:-1].reset_index(drop=True)
    live_bar = df.iloc[-1]
    last_closed = df_closed.iloc[-1]

    n = len(df_closed)
    atr_now = float(last_closed["ATR_14"])
    buffer = round(atr_now * 0.2, 2)

    check_low = min(float(last_closed["low"]), float(live_bar["low"]))
    check_high = max(float(last_closed["high"]), float(live_bar["high"]))
    price_now = round(float(live_bar["close"]), 2)

    zones = []
    start_idx = max(2, n - 80)

    for i in range(start_idx, n - 3):
        base = df_closed.iloc[i]
        leg = df_closed.iloc[i + 1]
        atr = float(leg["ATR_14"])
        if atr <= 0:
            continue

        base_body = abs(float(base["close"]) - float(base["open"]))
        leg_body = abs(float(leg["close"]) - float(leg["open"]))
        z_low = round(float(base["low"]), 2)
        z_high = round(float(base["high"]), 2)
        z_time = str(base["datetime"])

        # ฝั่ง BUY: Bullish OB และ Demand Zone (DZ)
        is_bull_ob = (base["close"] < base["open"]) and (leg["close"] > leg["open"]) and (leg_body > 1.1 * atr)
        is_dz = (base_body < 0.6 * atr) and (leg["close"] > leg["open"]) and (leg_body > 1.3 * atr)
        if is_bull_ob or is_dz:
            broken = any(float(df_closed["close"].iloc[j]) < z_low for j in range(i + 2, n - 1))
            if not broken:
                z_type = "Bullish OB + DZ" if (is_bull_ob and is_dz) else ("Bullish OB" if is_bull_ob else "Demand Zone (DZ)")
                zones.append({"side": "BUY", "type": z_type, "low": z_low, "high": z_high, "time": z_time})

        # ฝั่ง SELL: Bearish OB และ Supply Zone (SZ)
        is_bear_ob = (base["close"] > base["open"]) and (leg["close"] < leg["open"]) and (leg_body > 1.1 * atr)
        is_sz = (base_body < 0.6 * atr) and (leg["close"] < leg["open"]) and (leg_body > 1.3 * atr)
        if is_bear_ob or is_sz:
            broken = any(float(df_closed["close"].iloc[j]) > z_high for j in range(i + 2, n - 1))
            if not broken:
                z_type = "Bearish OB + SZ" if (is_bear_ob and is_sz) else ("Bearish OB" if is_bear_ob else "Supply Zone (SZ)")
                zones.append({"side": "SELL", "type": z_type, "low": z_low, "high": z_high, "time": z_time})

    hits = []
    for z in zones:
        if z["side"] == "BUY":
            if check_low <= z["high"] + buffer and price_now >= z["low"] - buffer:
                hits.append(z)
        else:
            if check_high >= z["low"] - buffer and price_now <= z["high"] + buffer:
                hits.append(z)

    return df_closed, price_now, round(atr_now, 2), hits


def get_m15_smc_context(df_closed: pd.DataFrame):
    n = len(df_closed)
    sh, sl = [], []
    for i in range(2, n - 2):
        if df_closed["high"].iloc[i] == df_closed["high"].iloc[i - 2 : i + 3].max():
            sh.append(round(float(df_closed["high"].iloc[i]), 2))
        if df_closed["low"].iloc[i] == df_closed["low"].iloc[i - 2 : i + 3].min():
            sl.append(round(float(df_closed["low"].iloc[i]), 2))

    recent_30 = df_closed.tail(30)
    eq_50 = round((float(recent_30["high"].max()) + float(recent_30["low"].min())) / 2, 2)
    return (
        f"- Swing High ล่าสุด (BSL): {sh[-3:]}\n"
        f"- Swing Low ล่าสุด (SSL): {sl[-3:]}\n"
        f"- Equilibrium 50% (30 แท่ง): {eq_50}"
    )


def send_telegram(message: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    for i in range(0, len(message), 4000):
        res = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message[i : i + 4000]},
            timeout=15,
        )
        if not res.ok:
            raise RuntimeError(f"ส่ง Telegram ไม่สำเร็จ: {res.text}")


# ==========================================
# เริ่มทำงาน
# ==========================================
now_utc = datetime.now(timezone.utc)
now_th = now_utc.astimezone(TH_TZ).strftime("%d/%m/%Y %H:%M น.")
state = load_alert_state(now_utc)

df = fetch_m15_data(SYMBOL, outputsize=150)
df_closed, price_now, atr_now, hits = find_active_zones_and_hits(df)

# คัดกรองเฉพาะโซนใหม่ที่ยังไม่เคยแจ้งเตือนภายใน COOLDOWN_HOURS ชั่วโมง
new_hits = [z for z in hits if not is_in_cooldown(make_zone_id(z), state, now_utc)]

if not hits:
    save_alert_state(state)
    print(f"[{now_th}] ราคา {SYMBOL} ({price_now}) ยังไม่เข้าโซน OB/DZ/SZ — ข้ามการแจ้งเตือน")
    raise SystemExit(0)

if not new_hits:
    save_alert_state(state)
    print(f"[{now_th}] ราคา {SYMBOL} ({price_now}) อยู่ในโซนเดิมที่แจ้งเตือนไปแล้ว — ข้ามการแจ้งเตือนซ้ำ")
    raise SystemExit(0)

# หากมีโซนใหม่ที่เพิ่งแตะ -> ให้ AI วิเคราะห์และส่งเข้า Telegram
hit_summary = "\n".join(
    [f"- [{h['side']}] {h['type']} ช่วงราคา {h['low']} - {h['high']} (เกิดเมื่อ {h['time']})" for h in new_hits[-4:]]
)
smc_ctx = get_m15_smc_context(df_closed)
table_m15 = df_closed[["datetime", "open", "high", "low", "close", "RSI_14"]].tail(18).round(2).to_string(index=False)

client = genai.Client(api_key=GEMINI_API_KEY)
prompt = f"""
คุณคือเทรดเดอร์ทองคำ ({SYMBOL}) สาย Smart Money Concept (SMC) สำหรับกรอบเวลา M15
เวลาปัจจุบัน (ไทย): {now_th} | ราคาล่าสุด: {price_now} | ATR(M15): {atr_now}

🚨 โซนใหม่ที่ราคาเพิ่งวิ่งเข้ามาแตะ:
{hit_summary}

โครงสร้าง M15 เพิ่มเติม:
{smc_ctx}

แท่งเทียน M15 ที่ปิดแล้วล่าสุด 18 แท่ง:
{table_m15}

กรุณาวิเคราะห์แบบกระชับมาก อ่านจบใน 15 วินาทีบนมือถือ (ห้ามใช้เครื่องหมาย ** หรือ ### ให้ใช้อีโมจิแทน):
1. คุณภาพของโซน (OB/DZ/SZ): โซนนี้น่าสนใจแค่ไหน อยู่ฝั่ง Discount หรือ Premium และมีโอกาสเป็นแค่จุดล่อ (Inducement) หรือไม่
2. สัญญาณยืนยันที่ต้องรอ: ต้องรอเห็นอะไรบน M15/M5 ก่อนเข้า (เช่น Liquidity Sweep + CHoCH หรือแท่งกลับตัว)
3. ระยะความเสี่ยงและเป้าหมาย: จุดเสียทรง (Invalidation/SL) และแนวสภาพคล่อง (BSL/SSL) ที่เป็นเป้าหมายใกล้สุด (ห้ามฟันธงให้กดออเดอร์ทันที)
"""

response = client.models.generate_content(
    model=GEMINI_MODEL,
    contents=prompt,
)

header = (
    f"🚨 แจ้งเตือน SMC M15 ({SYMBOL}) ราคาเข้าโซนใหม่!\n"
    f"🕒 เวลา: {now_th} | ราคา: {price_now}\n"
    f"🎯 โซนที่แตะ:\n{hit_summary}\n"
    + "-" * 32
    + "\n"
)
full_msg = header + response.text
send_telegram(full_msg)

# บันทึกประวัติโซนหลังจากส่ง Telegram สำเร็จแล้วเท่านั้น
for z in new_hits:
    state[make_zone_id(z)] = now_utc.isoformat()
save_alert_state(state)

print(f"[{now_th}] ✅ ส่งแจ้งเตือนโซนใหม่ ({len(new_hits)} โซน) เข้า Telegram และบันทึกประวัติเรียบร้อย!")
