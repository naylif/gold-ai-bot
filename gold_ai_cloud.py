import os
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
from google import genai

# 1. ดึงรหัสลับจาก GitHub Secrets
SYMBOL = "XAU/USD"
GEMINI_MODEL = "gemini-4-hydrogen"  # ตัวสำรองฟรี: "gemini-3.8-flash"
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
TWELVE_DATA_API_KEY = os.environ["TWELVE_DATA_API_KEY"]

TH_TZ = timezone(timedelta(hours=7))


def fetch_twelvedata(symbol: str, interval: str, outputsize: int = 250, show_rows: int = 15):
    """ดึงข้อมูลแท่งเทียนจาก Twelve Data และคำนวณ EMA 50, EMA 200, RSI 14, ATR 14"""
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY,
    }
    res = requests.get(url, params=params, timeout=20)
    res.raise_for_status()
    data = res.json()

    if data.get("status") != "ok" or "values" not in data:
        raise RuntimeError(f"ดึงข้อมูล {symbol} ({interval}) ไม่สำเร็จ: {data}")

    # Twelve Data เรียงจากใหม่ไปเก่า ต้องกลับลำดับเป็นเก่าไปใหม่ก่อนคำนวณอินดิเคเตอร์
    df = pd.DataFrame(data["values"]).iloc[::-1].reset_index(drop=True)
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.iloc[:-1].copy()  # ตัดแท่งล่าสุดที่ยังไม่ปิดออก

    # คำนวณอินดิเคเตอร์
    df["EMA_50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["EMA_200"] = df["close"].ewm(span=200, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = 100 - (100 / (1 + (gain / loss.replace(0, 1e-10))))

    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    num_cols = ["open", "high", "low", "close", "EMA_50", "EMA_200", "RSI_14", "ATR_14"]
    recent = df[["datetime"] + num_cols].tail(show_rows).copy()
    recent[num_cols] = recent[num_cols].round(2)
    return recent


def fetch_usd_economic_calendar():
    """ดึงปฏิทินข่าวเศรษฐกิจ USD (ระดับ High/Medium) สัปดาห์นี้เป็นเวลาไทย"""
    url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        res.raise_for_status()
        events = res.json()

        lines = []
        for ev in events:
            if ev.get("country") == "USD" and ev.get("impact") in ("High", "Medium"):
                raw_date = ev.get("date", "")
                try:
                    dt_th = datetime.fromisoformat(raw_date).astimezone(TH_TZ)
                    time_str = dt_th.strftime("%a %d/%m %H:%M น.")
                except ValueError:
                    time_str = raw_date

                impact = "🔴 สูง" if ev.get("impact") == "High" else "🟠 กลาง"
                title = ev.get("title", "-")
                forecast = ev.get("forecast") or "-"
                previous = ev.get("previous") or "-"
                lines.append(
                    f"- [{time_str}] ({impact}) {title} | คาดการณ์: {forecast} | ครั้งก่อน: {previous}"
                )

        return "\n".join(lines[:15]) if lines else "ไม่มีข่าวเศรษฐกิจ USD ระดับกลาง-สูงที่โดดเด่นในสัปดาห์นี้"
    except Exception as e:
        return f"(ดึงปฏิทินข่าวไม่สำเร็จชั่วคราว: {e})"


def fetch_gold_headlines(limit: int = 6):
    """ดึงหัวข้อข่าวทองคำและ Fed ล่าสุดจาก Google News RSS"""
    url = "https://news.google.com/rss/search?q=gold+price+XAUUSD+OR+Fed+rate+when:2d&hl=en-US&gl=US&ceid=US:en"
    try:
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        res.raise_for_status()
        root = ET.fromstring(res.content)
        items = root.findall(".//item")[:limit]
        headlines = [
            f"- {item.findtext('title', '').strip()} ({item.findtext('pubDate', '').strip()})"
            for item in items
            if item.findtext("title")
        ]
        return "\n".join(headlines) if headlines else "ไม่พบหัวข้อข่าวล่าสุด"
    except Exception as e:
        return f"(ดึงหัวข้อข่าวไม่สำเร็จชั่วคราว: {e})"


def send_telegram(message: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    for i in range(0, len(message), 4000):
        chunk = message[i : i + 4000]
        res = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": chunk},
            timeout=15,
        )
        if not res.ok:
            raise RuntimeError(f"ส่ง Telegram ไม่สำเร็จ: {res.text}")


# 2. รันระบบดึงข้อมูลทั้งหมด
df_d1 = fetch_twelvedata(SYMBOL, "1day", outputsize=250, show_rows=15)
df_h4 = fetch_twelvedata(SYMBOL, "4h", outputsize=250, show_rows=18)
calendar_text = fetch_usd_economic_calendar()
news_text = fetch_gold_headlines(limit=6)
now_th = datetime.now(TH_TZ).strftime("%d/%m/%Y %H:%M น.")

# 3. ให้ AI วิเคราะห์เชื่อมโยง
client = genai.Client(api_key=GEMINI_API_KEY)
prompt = f"""
คุณคือนักวิเคราะห์ทองคำ ({SYMBOL}) มืออาชีพทั้งสายเทคนิคและปัจจัยพื้นฐาน
เวลาปัจจุบัน (ไทย): {now_th}

=== ข้อมูลกราฟ Timeframe DAY (D1) ล่าสุด 15 แท่งที่ปิดแล้ว ===
{df_d1.to_string(index=False)}

=== ข้อมูลกราฟ Timeframe H4 ล่าสุด 18 แท่งที่ปิดแล้ว ===
{df_h4.to_string(index=False)}

=== ปฏิทินข่าวเศรษฐกิจ USD สัปดาห์นี้ (เวลาไทย) ===
{calendar_text}

=== หัวข้อข่าวทองคำและเศรษฐกิจโลกล่าสุด ===
{news_text}

กรุณาวิเคราะห์เชื่อมโยงข้อมูลทั้งหมดเป็นภาษาไทย แบบกระชับ อ่านง่ายบนมือถือ
(ห้ามใช้เครื่องหมาย ** หรือ ### ให้ใช้อีโมจิและหัวข้อแทนเพื่อให้แสดงผลใน Telegram สวยงาม)

แบ่งคำตอบเป็น 4 หัวข้อ:
1. ภาพรวม Multi-Timeframe (DAY vs H4): เทรนด์ใหญ่และจังหวะรองสอดคล้องหรือขัดแย้งกันอย่างไร พร้อมประเมิน RSI และ ATR
2. โซนแนวรับ-แนวต้านสำคัญ: ระบุช่วงราคาสำคัญจากกราฟ DAY และ H4
3. ผลกระทบจากข่าวเศรษฐกิจ: เชื่อมโยงข่าวและปฏิทินข่าว USD ว่าหนุนหรือกดดันทองคำ และควรระวังช่วงเวลาไหน
4. แผนเฝ้าสังเกต (Scenarios): เงื่อนไขยืนยันฝั่ง Buy/Sell และจุดเสียทรง (Invalidation) โดยห้ามฟันธงให้เข้าออเดอร์ทันที
"""

response = client.models.generate_content(
    model=GEMINI_MODEL,
    contents=prompt,
)

# 4. ส่งเข้า Telegram
latest_close = df_h4["close"].iloc[-1]
latest_atr_h4 = df_h4["ATR_14"].iloc[-1]
header = (
    f"☁️ วิเคราะห์ทองคำ {SYMBOL} (DAY + H4 + ข่าวเศรษฐกิจ)\n"
    f"🕒 อัปเดต: {now_th}\n"
    f"💰 ราคาปิด H4 ล่าสุด: {latest_close} | ATR(H4): {latest_atr_h4}\n"
    + "-" * 32
    + "\n"
)
full_message = header + response.text
print(full_message)
send_telegram(full_message)
print("✅ ส่งเข้า Telegram เรียบร้อย!")
