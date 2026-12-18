"""Diversified paper research universe, ranked by confirmed traded dollar volume."""
SECTORS = {
 'semiconductors': 'AMD TSM NVDA AVGO QCOM MU INTC ASML AMAT LRCX KLAC TXN ADI MRVL ARM',
 'technology': 'AAPL MSFT ORCL CRM IBM NOW PLTR ACN ADBE CSCO PANW CRWD SNOW NET INTU',
 'communication': 'META GOOGL NFLX DIS CMCSA T VZ TMUS',
 'consumer': 'AMZN TSLA HD LOW NKE MCD SBUX BKNG TJX F GM RCL ABNB',
 'financials': 'JPM BAC WFC C GS MS BLK SCHW V MA AXP USB COF',
 'energy': 'XOM CVX COP EOG SLB OXY MPC VLO PSX',
 'healthcare': 'LLY UNH JNJ ABBV MRK PFE TMO ABT AMGN DHR GILD BMY ISRG CVS',
 'industrials': 'CAT GE HON RTX LMT DE UNP UPS FDX BA ETN GEHC MMM',
 'consumer_staples': 'WMT COST PG KO PEP MDLZ CL PM MO KR',
 'materials': 'LIN APD FCX NEM NUE DOW DD',
 'utilities': 'NEE SO DUK AEP EXC CEG',
 'real_estate': 'PLD AMT EQIX O WELL',
 'diversified_etf': 'IWM DIA VTI VOO SCHB',
 'sector_etf': 'XLK XLF XLE XLI XLV XLP XLY XLU XLB XLC XLRE',
}
SECTOR_LOOKUP = {s: sector for sector, names in SECTORS.items() for s in names.split()}
DEFAULT_UNIVERSE = tuple(SECTOR_LOOKUP)


def liquid_watchlist(bars_by_symbol, symbols, maximum=40, min_turnover=10000):
    """Re-rank each scan; no stale or insufficient minute-volume evidence."""
    ranked = []
    for symbol in symbols:
        bars = bars_by_symbol.get(symbol)
        if bars is None or len(bars) < 20:
            continue
        turnover = float((bars.close.astype(float) * bars.volume.astype(float)).sum())
        if turnover >= min_turnover:
            ranked.append((turnover, symbol))
    return [s for _, s in sorted(ranked, reverse=True)[:maximum]]
