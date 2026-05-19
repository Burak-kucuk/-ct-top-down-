import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

# --- PARİTE HARİTASI ---
PARITIES = {
    "1": {"name": "XAUUSD (Ons Altın)", "ticker": "GC=F", "pip_multiplier": 100, "sl_pad": 1.5},
    "2": {"name": "US100 (Nasdaq 100)", "ticker": "NQ=F", "pip_multiplier": 1, "sl_pad": 15.0},
    "3": {"name": "XAGUSD (Gümüş)", "ticker": "SI=F", "pip_multiplier": 1000, "sl_pad": 0.15}
}

START_BALANCE = 10000.0
RISK_PER_TRADE = 1.0  # %1 Risk

def calculate_ema_pure(series, period):
    """Saf Python ile Üstel Hareketli Ortalama (EMA) Hesaplama"""
    return series.ewm(span=period, adjust=False).mean()

def fetch_all_timeframes(ticker):
    """Her zaman dilimi için ayrı ayrı geçmiş verileri indirir."""
    print("[+] Çoklu Zaman Dilimi (4H, 1H, 15M, 5M) verileri indiriliyor...")
    
    df_4h = yf.download(ticker, period="3mo", interval="4h", progress=False).dropna()
    df_1h = yf.download(ticker, period="1mo", interval="1h", progress=False).dropna()
    df_15m = yf.download(ticker, period="1mo", interval="15m", progress=False).dropna()
    df_5m = yf.download(ticker, period="5d", interval="5m", progress=False).dropna()
    
    # Sütun temizliği (MultiIndex koruması)
    for df in [df_4h, df_1h, df_15m, df_5m]:
        if isinstance(df.columns, pd.MultiIndex): 
            df.columns = df.columns.droplevel(1)
            
    # Zaman dilimlerini New York saatine senkronize etme
    df_4h.index = df_4h.index.tz_convert('America/New_York')
    df_1h.index = df_1h.index.tz_convert('America/New_York')
    df_15m.index = df_15m.index.tz_convert('America/New_York')
    df_5m.index = df_5m.index.tz_convert('America/New_York')
    
    return df_4h, df_1h, df_15m, df_5m

def analyze_top_down_ict(df_4h, df_1h, df_15m, df_5m):
    """4H -> 1H -> 15M -> 5M akışına göre kurumsal süzgeç analizi yapar."""
    
    # ----------------------------------------------------
    # ADIM 1: 4 SAATLİK (4H) - MAKRO TREND ANALİZİ
    # ----------------------------------------------------
    # 4H grafiğinde 20 periyotluk kurumsal EMA üstündeysek BULLISH, altındaysak BEARISH
    df_4h['EMA_20'] = calculate_ema_pure(df_4h['Close'], 20)
    macro_trend = "BULLISH" if df_4h['Close'].iloc[-1] > df_4h['EMA_20'].iloc[-1] else "BEARISH"
    
    # ----------------------------------------------------
    # ADIM 2: 1 SAATLİK (1H) - DEALING RANGE & OTE TESPİTİ
    # ----------------------------------------------------
    # Son 50 mumun en yüksek ve en düşüğü üzerinden kurumsal OTE kutusu hesaplanır
    high_1h = df_1h['High'].rolling(window=50).max().iloc[-1]
    low_1h = df_1h['Low'].rolling(window=50).min().iloc[-1]
    range_1h = high_1h - low_1h
    
    ote_620 = high_1h - (range_1h * 0.62)
    ote_705 = high_1h - (range_1h * 0.705)
    ote_790 = high_1h - (range_1h * 0.79)
    
    # ----------------------------------------------------
    # ADIM 3: 15 DAKİKALIK (15M) - LİKİDİTE VE iFVG KONTROLÜ
    # ----------------------------------------------------
    # Son 24 saatlik (Dünün) en yüksek ve en düşüğü (PDH/PDL) 15M verisinden süzülür
    pdh_15m = df_15m['High'].iloc[-96:].max() # 15M grafikte 96 mum 1 gün eder
    pdl_15m = df_15m['Low'].iloc[-96:].min()
    
    current_price = df_5m['Close'].iloc[-1]
    current_high = df_5m['High'].iloc[-1]
    current_low = df_5m['Low'].iloc[-1]
    
    # 15M iFVG Onayları
    ifvg_bullish_15m = False
    ifvg_bearish_15m = False
    if len(df_15m) >= 4:
        # Boğa yönlü iFVG kontrolü
        if df_15m['High'].iloc[-2] < df_15m['Low'].iloc[-4] and df_15m['Close'].iloc[-1] > df_15m['Low'].iloc[-4]:
            ifvg_bullish_15m = True
        # Ayı yönlü iFVG kontrolü
        if df_15m['Low'].iloc[-2] > df_15m['High'].iloc[-4] and df_15m['Close'].iloc[-1] < df_15m['High'].iloc[-4]:
            ifvg_bearish_15m = True

    # Likidite süpürme durumu kontrolü
    sweep_status = "Gözlemlenmiyor (Hacim Toplama Safhası)"
    if current_low < pdl_15m: 
        sweep_status = "🔥 15M LİKİDİTE SÜPÜRÜLDÜ: Fiyat dünün en düşüğünü (PDL) avladı!"
    elif current_high > pdh_15m: 
        sweep_status = "🔥 15M LİKİDİTE SÜPÜRÜLDÜ: Fiyat dünün en yükseğini (PDH) avladı!"

    # ----------------------------------------------------
    # ADIM 4: 5 DAKİKALIK (5M) - ZAMAN VE TETİK SÜZGECİ
    # ----------------------------------------------------
    current_time_ny = df_5m.index[-1]
    ch = current_time_ny.hour
    
    killzone = "Seans Dışı (No Killzone)"
    if 2 <= ch < 5: killzone = "London Killzone (Londra Açılışı)"
    elif 7 <= ch < 10: killzone = "New York Open Killzone (Amerika Açılışı)"
    elif 10 <= ch < 12: killzone = "London Close / Silver Bullet (Hacim Kuşağı)"

    # Haber saatleri engeli (08:30 ve 14:00)
    minute = current_time_ny.minute
    is_news_time = False
    if current_time_ny.weekday() < 5:
        if ch == 8 and (15 <= minute <= 59): is_news_time = True
        if ch == 14 and (0 <= minute <= 45): is_news_time = True

    matrix_details = {
        "price": current_price, "ny_time": current_time_ny.strftime('%H:%M'), "killzone": killzone,
        "macro_trend": macro_trend, "ote_high": ote_620, "ote_low": ote_790, "pdh": pdh_15m, "pdl": pdl_15m,
        "sweep_status": sweep_status, "ifvg_bull": ifvg_bullish_15m, "ifvg_bear": ifvg_bearish_15m,
        "is_news_time": is_news_time
    }
    return matrix_details

def generate_execution_verdict(matrix, p_config):
    """Tüm zaman dilimlerindeki şartları birleştirerek kesin emri kurgular."""
    price = matrix["price"]
    
    if matrix["is_news_time"]:
        return "🛑 EMİR DURUMU: İŞLEME GİRİLMEZ (KORUMA MODU)\n" \
               "💡 GEREKÇE: 15M/5M grafiklerinde yüksek volatilite oluşturan ABD Haber Blokajı devrede."
               
    if "Seans Dışı" in matrix["killzone"]:
        return "🛑 EMİR DURUMU: İŞLEME GİRİLMEZ (PASİF ZAMAN DİLİMİ)\n" \
               "💡 GEREKÇE: Kurumsal hacim düşük. 4H trendi korunduğu halde 5M tetik seansları aktif değil."

    # --- TOP-DOWN LONG ALGORİTMASI ---
    # Süzgeç: 4H Trend Bullish + 1H OTE İçinde + (15M Likidite Süpürme OR 15M iFVG Desteği)
    if matrix["macro_trend"] == "BULLISH":
        if matrix["ote_low"] <= price <= matrix["ote_high"]:
            if "PDL" in matrix["sweep_status"] or matrix["ifvg_bull"]:
                sl = price - (p_config['sl_pad'] * 3) # Güvenli stop aralığı
                tp = price + (abs(price - sl) * 2)
                lot = round((START_BALANCE * (RISK_PER_TRADE / 100)) / (abs(price - sl) * p_config['pip_multiplier']), 2)
                
                return f"🚀 EMİR DURUMU: 🔥 🔥 TOP-DOWN CONFIRMED BUY EMİR GİRİŞİ\n" \
                       f"💡 GEREKÇE: 4H Ana Trend Alıcı, Fiyat 1H OTE İndirim Bölgesinde. \n" \
                       f"   15M boyutunda likidite temizliği/iFVG onayı tamamlandı. 5M Giriş tetiklendi.\n\n" \
                       f"📥 [İŞLEM PARAMETRELERİ]\n" \
                       f"   -> Giriş (Entry): {price:.2f}\n" \
                       f"   -> Zarar Kes (SL): {sl:.2f}\n" \
                       f"   -> Kar Al (TP):   {tp:.2f}\n" \
                       f"   -> Önerilen Risk: {lot} Standart Lot"

    # --- TOP-DOWN SHORT ALGORİTMASI ---
    # Süzgeç: 4H Trend Bearish + 1H OTE İçinde + (15M Likidite Süpürme OR 15M iFVG Direnci)
    elif matrix["macro_trend"] == "BEARISH":
        if matrix["ote_high"] <= price <= matrix["ote_low"]: # Ters yönlü premium dengesi
            if "PDH" in matrix["sweep_status"] or matrix["ifvg_bear"]:
                sl = price + (p_config['sl_pad'] * 3)
                tp = price - (abs(sl - price) * 2)
                lot = round((START_BALANCE * (RISK_PER_TRADE / 100)) / (abs(sl - price) * p_config['pip_multiplier']), 2)
                
                return f"🚀 EMİR DURUMU: 🔥 🔥 TOP-DOWN CONFIRMED SELL EMİR GİRİŞİ\n" \
                       f"💡 GEREKÇE: 4H Ana Trend Satıcı, Fiyat 1H OTE Pahalılık Bölgesinde. \n" \
                       f"   15M boyutunda tepe likiditesi avlandı/iFVG çalıştı. 5M Giriş tetiklendi.\n\n" \
                       f"📤 [İŞLEM PARAMETRELERİ]\n" \
                       f"   -> Giriş (Entry): {price:.2f}\n" \
                       f"   -> Zarar Kes (SL): {sl:.2f}\n" \
                       f"   -> Kar Al (TP):   {tp:.2f}\n" \
                       f"   -> Önerilen Risk: {lot} Standart Lot"

    return "⏳ EMİR DURUMU: İŞLEME GİRİLMEZ (ZAMAN DİLİMLERİ ARASI UYUMSUZLUK)\n" \
           "💡 GEREKÇE: 4H makro yönü onaylı ancak alt zaman dilimlerinde (1H OTE veya 15M Likidite Avı)\n" \
           "   zincirleme şartlar henüz birbirini doğrulamadı. Kusursuz kurulum için beklemeye devam edin."

if __name__ == "__main__":
    print("="*75)
    print("      ICT MULTI-TIMEFRAME QUANT ENGINE v4.0 (TOP-DOWN ANALYSIS)")
    print("="*75)
    print("Analiz edilecek enstrüman numarasını girin:")
    print("1 -> XAUUSD (Ons Altın)      | 2 -> US100 (Nasdaq 100)    | 3 -> XAGUSD (Gümüş)")
    print("="*75)
    
    secim = input("Seçiminiz: ").strip()
    
    if secim not in PARITIES:
        print("❌ Hatalı seçim!")
    else:
        selected_parity = PARITIES[secim]
        df_4h, df_1h, df_15m, df_5m = fetch_all_timeframes(selected_parity['ticker'])
        
        matrix = analyze_top_down_ict(df_4h, df_1h, df_15m, df_5m)
        verdict = generate_execution_verdict(matrix, selected_parity)
        
        # --- MATRİKS TERMINAL EKRANI ---
        print("\n" + "╔" + "═"*71 + "╗")
        print(f"║ 📊 INSTITUTIONAL RISK ANALYSIS PANEL - {selected_parity['name'].upper()} ║")
        print("╚" + "═"*71 + "╝")
        
        print(f" 🟩 [4H MATRIX]  Makro Yapı ve Kurumsal Akış:   " + (f"📈 BULLISH (Alıcı)" if matrix['macro_trend'] == "BULLISH" else f"📉 BEARISH (Satıcı)"))
        print(f" 🟦 [1H MATRIX]  İdeal OTE Ticaret Alanı:      {matrix['ote_low']:.2f} - {matrix['ote_high']:.2f} USD")
        print(f" 🟨 [15M MATRIX] Günlük Likidite Sınırları:     PDH: {matrix['pdh']:.2f} | PDL: {matrix['pdl']:.2f} USD")
        print(f" 🟨 [15M MATRIX] Dynamic Likidite Durumu:       {matrix['sweep_status']}")
        print(f" 🟨 [15M MATRIX] Inversion FVG Sinyali:        " + ("Evet (Yapı Güçlü)" if (matrix['ifvg_bull'] or matrix['ifvg_bear']) else "Hayır (Yapı Kararsız)"))
        print(f" 🟪 [5M MATRIX]  Anlık Canlı Fiyat Noktası:     {matrix['price']:.2f} USD")
        print(f" 🟪 [5M MATRIX]  New York / Aktif Makro Seans:   {matrix['ny_time']} | {matrix['killzone']}")
        
        print("=" * 73)
        print(verdict)
        print("=" * 73)
