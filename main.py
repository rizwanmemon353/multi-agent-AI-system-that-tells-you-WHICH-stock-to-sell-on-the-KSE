# ============================================================
#  AI Agents for Finance — CrewAI Demo (Pakistan Edition)
#  IBA Karachi | Computational Content Analysis (Spring 2026)
#  MODIFIED: Portfolio Sell Decision — OGDC vs LUCK
# ============================================================
#
#  SETUP — run this once in your terminal:
#  pip install crewai crewai-tools requests beautifulsoup4 pandas
#
#  NEW QUESTION ANSWERED:
#  "I have 5000 shares of each OGDC and LUCK.
#   I need PKR 50,000 in cash. Which should I sell?"
#
#  HOW TO RUN:
#  1. Paste your openai key in .env file
#  2. Run this file in PyCharm (Shift+F10)
#  3. Watch four AI agents collaborate to answer your sell decision
# ============================================================

import os
import re
import requests
import pandas as pd
from io import StringIO
from bs4 import BeautifulSoup
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

from dotenv import load_dotenv
load_dotenv()

# ── Which LLM to use ─────────────────────────────────────────────────────────
llm = LLM(
    model="ollama/qwen2.5:7b",
    base_url="http://localhost:11434",
    api_key="ollama",
    temperature=0.2,
    max_tokens=800
)


# ============================================================
# STEP 2 — TOOLS
# ============================================================


@tool("get_psx_stock_data")
def get_psx_stock_data(symbol: str) -> str:
    """
    Fetch live stock data for a KSE-listed company by scraping the official
    PSX Data Portal (dps.psx.com.pk).

    Common KSE-100 symbols:
      OGDC  = Oil & Gas Development Company
      ENGRO = Engro Corporation
      HBL   = Habib Bank Limited
      LUCK  = Lucky Cement
      MARI  = Mari Petroleum
      PSO   = Pakistan State Oil
      MCB   = MCB Bank
      HUBC  = Hub Power Company
    """
    symbol  = symbol.upper().strip()
    url     = f"https://dps.psx.com.pk/company/{symbol}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept"          : "text/html,application/xhtml+xml",
        "Accept-Language" : "en-US,en;q=0.9",
    }

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
    except Exception as e:
        return f"Could not reach PSX Data Portal for {symbol}: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")
    text = soup.get_text(separator="\n", strip=True)
    lines = [l.strip() for l in text.splitlines() if l.strip()]

    def find_after(label, search_lines, window=4):
        for i, line in enumerate(search_lines):
            if label.lower() in line.lower():
                for j in range(i + 1, min(i + 1 + window, len(search_lines))):
                    candidate = search_lines[j].strip()
                    if candidate and candidate != label:
                        return candidate
        return "N/A"

    def extract_number(s):
        match = re.search(r"[\d,]+\.?\d*", str(s).replace(",", ""))
        return match.group().replace(",", "") if match else "N/A"

    price = "N/A"
    price_match = re.search(r'Rs\.?\s*([\d,]+\.?\d*)', text)
    if price_match:
        price = price_match.group(1).replace(",", "")

    change     = "N/A"
    change_pct = "N/A"
    change_match = re.search(
        r'([\+\-]?\d+\.?\d*)\s*\n\s*\(([\+\-]?\d+\.?\d*)%\)', text
    )
    if change_match:
        change     = change_match.group(1)
        change_pct = change_match.group(2)

    open_price  = find_after("Open",   lines)
    high        = find_after("High",   lines)
    low         = find_after("Low",    lines)
    volume      = find_after("Volume", lines)
    ldcp        = find_after("LDCP",   lines)

    week52 = "N/A"
    for line in lines:
        if re.search(r'\d+\.\d+\s*[—–-]+\s*\d+\.\d+', line):
            week52 = line.strip()
            break

    pe = "N/A"
    for line in lines:
        if "p/e" in line.lower() or "p/e ratio" in line.lower():
            num = extract_number(line)
            if num != "N/A":
                pe = num
                break
            else:
                pe = find_after("P/E", lines)
            break

    yr1_change  = find_after("1-Year Change",  lines)
    ytd_change  = find_after("YTD Change",     lines)
    mkt_cap     = find_after("Market Cap",     lines)

    eps = "N/A"
    for i, line in enumerate(lines):
        if line.strip().upper() == "EPS":
            for j in range(i + 1, min(i + 6, len(lines))):
                num = extract_number(lines[j])
                if num != "N/A":
                    eps = f"Rs {num}"
                    break
            break

    shares = find_after("Shares", lines)

    sector = "N/A"
    for line in lines:
        if "OIL" in line.upper() or "GAS" in line.upper() or "BANK" in line.upper() \
                or "CEMENT" in line.upper() or "EXPLORATION" in line.upper() \
                or "SECTOR" in line.upper():
            if len(line) < 80:
                sector = line.strip()
                break

    dividends = []
    for i, line in enumerate(lines):
        if re.search(r'(cash dividend|bonus|right)', line, re.IGNORECASE):
            if i + 2 < len(lines):
                payout_line = f"{lines[i]} — {lines[i+1]}"
                dividends.append(payout_line)
        if len(dividends) >= 3:
            break
    div_summary = "; ".join(dividends) if dividends else "See dps.psx.com.pk/payouts"

    return (
        f"===== PSX STOCK DATA: {symbol} =====\n"
        f"Source          : PSX Data Portal (dps.psx.com.pk/company/{symbol})\n"
        f"Sector          : {sector}\n"
        f"\n--- PRICE ---\n"
        f"Current Price   : Rs {price}\n"
        f"Change Today    : {change} ({change_pct}%)\n"
        f"Open            : Rs {open_price}\n"
        f"Day High        : Rs {high}\n"
        f"Day Low         : Rs {low}\n"
        f"LDCP            : Rs {ldcp}\n"
        f"Volume          : {volume}\n"
        f"52-Week Range   : {week52}\n"
        f"\n--- VALUATION ---\n"
        f"P/E Ratio (TTM) : {pe}\n"
        f"EPS (Annual)    : {eps}\n"
        f"1-Year Return   : {yr1_change}\n"
        f"YTD Return      : {ytd_change}\n"
        f"\n--- COMPANY ---\n"
        f"Market Cap      : {mkt_cap} (000s PKR)\n"
        f"Shares Issued   : {shares}\n"
        f"Recent Dividends: {div_summary}\n"
        f"Full Profile    : https://dps.psx.com.pk/company/{symbol}"
    )


@tool("get_pakistan_macro_data")
def get_pakistan_macro_data(indicator: str) -> str:
    """
    Fetch Pakistani macroeconomic data from the World Bank API.

    Available indicators:
      cpi             = Inflation / Consumer Price Index (annual %)
      gdp_growth      = GDP Growth Rate (annual %)
      gdp_usd         = GDP in current US dollars
      unemployment    = Unemployment Rate (%)
      remittances     = Personal remittances received (% of GDP)
      current_account = Current account balance (% of GDP)
      fx_reserves     = Total FX reserves in months of imports
    """
    WB_CODES = {
        "cpi"             : ("FP.CPI.TOTL.ZG",        "CPI Inflation (annual %)"),
        "gdp_growth"      : ("NY.GDP.MKTP.KD.ZG",     "GDP Growth Rate (annual %)"),
        "gdp_usd"         : ("NY.GDP.MKTP.CD",         "GDP (current USD)"),
        "unemployment"    : ("SL.UEM.TOTL.ZS",         "Unemployment Rate (%)"),
        "remittances"     : ("BX.TRF.PWKR.DT.GD.ZS",  "Remittances (% of GDP)"),
        "current_account" : ("BN.CAB.XOKA.GD.ZS",     "Current Account Balance (% of GDP)"),
        "fx_reserves"     : ("FI.RES.TOTL.MO",         "FX Reserves (months of imports)"),
    }

    indicator = indicator.lower().strip()
    if indicator not in WB_CODES:
        return (
            f"Unknown indicator '{indicator}'.\n"
            f"Choose from: {', '.join(WB_CODES.keys())}"
        )

    code, label = WB_CODES[indicator]
    url = (
        f"https://api.worldbank.org/v2/country/PK/indicator/{code}"
        f"?format=json&mrv=6&per_page=6"
    )

    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if not data or len(data) < 2 or not data[1]:
            return f"No data returned for '{indicator}' from World Bank API."

        rows = []
        for obs in data[1]:
            year  = obs.get("date", "N/A")
            value = obs.get("value")
            if value is not None:
                rows.append(f"  {year}: {value:.2f}")

        if not rows:
            return f"World Bank has data for '{indicator}' but recent values are null."

        return (
            f"===== WORLD BANK DATA: PAKISTAN =====\n"
            f"Indicator  : {label}\n"
            f"Source     : World Bank Development Indicators\n"
            f"Recent values (newest first):\n"
            + "\n".join(rows)
        )

    except Exception as e:
        return f"Error fetching World Bank data for '{indicator}': {str(e)}"


@tool("get_sbp_policy_rate")
def get_sbp_policy_rate(input: str = "") -> str:
    """
    Scrape the current SBP Policy Rate from the State Bank of Pakistan website.
    No input needed — pass any string or leave blank.
    """
    url     = "https://www.sbp.org.pk/m_policy/index.asp"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; research-bot)"}

    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        text = soup.get_text(separator=" ", strip=True)

        matches = re.findall(
            r'(?:policy\s*rate|rate)[^\d]{0,40}(\d{1,2}(?:\.\d{1,2})?)\s*(?:percent|%)',
            text, re.IGNORECASE
        )

        if matches:
            rate = matches[0]
            return (
                f"===== SBP POLICY RATE =====\n"
                f"Current Rate : {rate}%\n"
                f"Source       : State Bank of Pakistan (sbp.org.pk)\n"
                f"Interpretation: This is Pakistan's risk-free benchmark rate.\n"
                f"  - A stock's dividend yield above this rate may signal value.\n"
                f"  - A stock's dividend yield below this rate means bonds pay more."
            )

        snippet = " ".join(text.split())[:600]
        return (
            f"SBP Monetary Policy page content (extract policy rate from this):\n"
            f"{snippet}"
        )

    except Exception as e:
        return (
            f"Could not fetch live rate (network error: {e}).\n"
            f"Most recent known SBP Policy Rate: 12.0% (as of early 2025).\n"
            f"Verify at: https://www.sbp.org.pk/m_policy/index.asp"
        )


@tool("get_pakistan_financial_news")
def get_pakistan_financial_news(company_name: str) -> str:
    """
    Fetch recent financial news headlines for a Pakistani company from
    Business Recorder (brecorder.com).

    Pass PSX ticker symbol: 'OGDC', 'LUCK', 'HBL', etc.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept"         : "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    headlines = []
    symbol = company_name.upper().strip().split()[0]
    br_url = f"https://www.brecorder.com/company/{symbol}"

    try:
        resp = requests.get(br_url, headers=headers, timeout=12)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            for selector in [
                "h1.story-title", "h2.story-title",
                ".stories-list a", ".article-list a",
                "article h2 a", "article h3 a",
                ".content-list li a", ".news-list a",
                "h1 a", "h2 a", "h3 a",
            ]:
                for tag in soup.select(selector):
                    text = tag.get_text(strip=True)
                    if (text and len(text) > 25
                            and text not in headlines
                            and not text.lower().startswith(("login", "register", "subscribe"))):
                        headlines.append(("Business Recorder", text))
                    if len(headlines) >= 6:
                        break
                if len(headlines) >= 6:
                    break

            if not headlines:
                for a in soup.find_all("a", href=True):
                    href = a.get("href", "")
                    text = a.get_text(strip=True)
                    if ("/news/" in href or "/story/" in href) and len(text) > 30:
                        if text not in [h[1] for h in headlines]:
                            headlines.append(("Business Recorder", text))
                    if len(headlines) >= 6:
                        break
    except Exception:
        pass

    if len(headlines) < 3:
        search_query = company_name.replace(" ", "+")
        br_search_url = f"https://www.brecorder.com/search/{search_query}"
        try:
            resp2 = requests.get(br_search_url, headers=headers, timeout=12)
            if resp2.status_code == 200:
                soup2 = BeautifulSoup(resp2.text, "html.parser")
                for a in soup2.find_all("a", href=True):
                    href = a.get("href", "")
                    text = a.get_text(strip=True)
                    if ("/news/" in href) and len(text) > 30:
                        if text not in [h[1] for h in headlines]:
                            headlines.append(("Business Recorder", text))
                    if len(headlines) >= 6:
                        break
        except Exception:
            pass

    if len(headlines) < 3:
        company_lookup = {
            "OGDC": "OGDCL Oil Gas Development Pakistan",
            "HBL" : "Habib Bank Limited Pakistan",
            "LUCK": "Lucky Cement Pakistan",
            "MARI": "Mari Petroleum Pakistan",
            "PSO" : "Pakistan State Oil PSO",
            "MCB" : "MCB Bank Pakistan",
            "HUBC": "Hub Power Pakistan",
        }
        search_term = company_lookup.get(symbol, f"{company_name} Pakistan stock")
        rss_url = (
            f"https://news.google.com/rss/search"
            f"?q={requests.utils.quote(search_term)}"
            f"+site:brecorder.com+OR+site:tribune.com.pk+OR+site:dawn.com"
            f"&hl=en-PK&gl=PK&ceid=PK:en"
        )
        try:
            rss_resp = requests.get(rss_url, headers=headers, timeout=12)
            rss_soup = BeautifulSoup(rss_resp.content, "xml")
            for item in rss_soup.find_all("item")[:8]:
                title = item.find("title")
                source_tag = item.find("source")
                if title:
                    text   = title.get_text(strip=True)
                    source = source_tag.get_text(strip=True) if source_tag else "Google News"
                    keywords = [symbol.lower(), company_name.lower().split()[0]]
                    if any(k in text.lower() for k in keywords) and len(text) > 20:
                        if text not in [h[1] for h in headlines]:
                            headlines.append((source, text))
                if len(headlines) >= 7:
                    break
        except Exception:
            pass

    if not headlines:
        return (
            f"No recent headlines found for '{company_name}'.\n"
            f"Try the full company name e.g. 'Lucky Cement' instead of 'LUCK'."
        )

    numbered = "\n".join(
        f"  [{i + 1}] [{src}] {text}"
        for i, (src, text) in enumerate(headlines[:7])
    )

    return (
        f"===== PAKISTAN FINANCIAL NEWS: {company_name.upper()} =====\n"
        f"Sources: Business Recorder, Express Tribune, Dawn\n"
        f"Recent Headlines:\n{numbered}\n\n"
        f"Note: Classify each headline as Positive, Negative, or Neutral "
        f"for investors in {company_name}."
    )


# ============================================================
# STEP 3 — AGENTS
# Now we have 4 agents:
#   1. psx_analyst    — fetches data for BOTH stocks
#   2. news_analyst   — fetches news for BOTH stocks
#   3. strategist     — evaluates long-term outlook for both
#   4. portfolio_advisor — answers the sell decision question  ← NEW
# ============================================================

psx_analyst = Agent(
    role="KSE-100 Quantitative Analyst",
    goal=(
        "Retrieve and compare financial metrics for TWO KSE-listed companies "
        "simultaneously, contextualising them against Pakistan's macro environment."
    ),
    backstory=(
        "You are a senior analyst at a leading Karachi brokerage. You specialise in "
        "side-by-side stock comparisons. You always check current prices first so "
        "you can calculate how many shares need to be sold to raise a target cash amount."
    ),
    tools=[get_psx_stock_data, get_pakistan_macro_data, get_sbp_policy_rate],
    llm=llm,
    verbose=True,
)

news_analyst = Agent(
    role="Pakistan Financial News & Sentiment Analyst",
    goal=(
        "Analyse Business Recorder headlines for TWO companies and compare "
        "their sentiment scores to identify which has better market momentum."
    ),
    backstory=(
        "You follow Pakistani corporate news closely. You understand that "
        "SECP notices, gas pricing, IMF tranches, and circular debt move KSE "
        "stocks significantly. You classify every headline and compare sentiment "
        "across multiple companies side by side."
    ),
    tools=[get_pakistan_financial_news],
    llm=llm,
    verbose=True,
)

strategist = Agent(
    role="Senior Investment Strategist — Pakistan Equities",
    goal=(
        "Synthesise quantitative data and news sentiment for both OGDC and LUCK "
        "into a clear comparative long-term outlook for each stock."
    ),
    backstory=(
        "You have managed equity portfolios on the KSE for over a decade. "
        "You assess Pakistan-specific risks: policy rate direction, PKR depreciation, "
        "energy regulation, IMF milestones, and circular debt. "
        "You always compare stocks in pairs when advising portfolio decisions."
    ),
    tools=[],
    llm=llm,
    verbose=True,
)

# ── NEW AGENT ─────────────────────────────────────────────────────────────────
portfolio_advisor = Agent(
    role="Personal Portfolio Sell Decision Advisor",
    goal=(
        "Answer a specific, practical question: the investor holds 5,000 shares each "
        "of OGDC and LUCK and urgently needs PKR 50,000 in cash. "
        "Determine exactly how many shares of which stock to sell, and explain why."
    ),
    backstory=(
        "You are a personal finance advisor for retail investors on the KSE. "
        "You combine live price data, sentiment, and strategic outlook to give "
        "concrete, actionable sell recommendations. "
        "You always calculate the minimum shares to sell to meet a cash target, "
        "compare both options, and account for brokerage costs and future potential."
    ),
    tools=[get_psx_stock_data],   # can re-fetch prices to double-check
    llm=llm,
    verbose=True,
)


# ============================================================
# STEP 4 — TASKS
# ============================================================

task_quant = Task(
    description=(
        "Analyse TWO companies side by side:\n"
        "  Company A: Oil & Gas Development Company (symbol: OGDC)\n"
        "  Company B: Lucky Cement (symbol: LUCK)\n\n"
        "Step 1: Fetch stock data for OGDC using get_psx_stock_data('OGDC').\n"
        "Step 2: Fetch stock data for LUCK using get_psx_stock_data('LUCK').\n"
        "Step 3: Fetch SBP policy rate using get_sbp_policy_rate.\n"
        "Step 4: Fetch CPI inflation using get_pakistan_macro_data('cpi').\n\n"
        "Step 5: For each stock, calculate:\n"
        "  - Shares needed to raise PKR 50,000 = 50,000 / current_price\n"
        "  - Round UP to the nearest whole share\n"
        "  - Total value if selling those shares\n\n"
        "Step 6: Write a 200-word comparison covering: current prices, P/E ratios, "
        "dividend yields vs SBP rate, 52-week performance, and shares-to-sell calculation."
    ),
    expected_output=(
        "A side-by-side comparison of OGDC and LUCK metrics, "
        "including a clear calculation of shares needed to raise PKR 50,000 from each."
    ),
    agent=psx_analyst,
)

task_sentiment = Task(
    description=(
        "Fetch and compare recent news sentiment for BOTH companies.\n\n"
        "Step 1: Call get_pakistan_financial_news('OGDC') — classify each headline "
        "        as Positive, Negative, or Neutral.\n"
        "Step 2: Call get_pakistan_financial_news('LUCK') — classify each headline "
        "        as Positive, Negative, or Neutral.\n\n"
        "Step 3: Compute sentiment score for each:\n"
        "        Score = (number Positive) minus (number Negative)\n\n"
        "Step 4: Write a 150-word comparison of sentiment:\n"
        "        Which stock has stronger positive momentum?\n"
        "        Which has more regulatory or operational risk right now?\n"
        "        Focus on Pakistan-specific factors: circular debt, gas pricing, "
        "        cement demand cycle, PSDP spending, IMF programme."
    ),
    expected_output=(
        "Classified headlines for both OGDC and LUCK, sentiment scores for each, "
        "and a 150-word comparative narrative on which has better current momentum."
    ),
    agent=news_analyst,
)

task_strategy = Task(
    description=(
        "Based on the quantitative data and sentiment reports for OGDC and LUCK:\n\n"
        "Write a 150-word comparative strategic outlook answering:\n"
        "  1. Which stock has stronger long-term fundamentals on the KSE?\n"
        "  2. Which sector (Oil & Gas vs Cement) has better near-term tailwinds "
        "     given Pakistan's current economic cycle?\n"
        "  3. If you HAD to hold one and sell from the other, which would you hold?\n\n"
        "Focus on: Pakistan's energy policy, PSDP infrastructure spending, "
        "SBP rate direction, PKR stability, and IMF programme conditionality."
    ),
    expected_output=(
        "A 150-word strategic comparison of OGDC vs LUCK with a clear view "
        "on which is the stronger long-term hold in the KSE-100."
    ),
    agent=strategist,
    context=[task_quant, task_sentiment],
)

# ── NEW TASK ──────────────────────────────────────────────────────────────────
task_sell_decision = Task(
    description=(
        "INVESTOR SITUATION:\n"
        "  - Holds: 5,000 shares of OGDC\n"
        "  - Holds: 5,000 shares of LUCK\n"
        "  - Needs: PKR 50,000 in cash URGENTLY\n"
        "  - Question: Which stock should they sell (and how many shares)?\n\n"
        "You have received:\n"
        "  (a) Quantitative data including current prices for both stocks\n"
        "  (b) Sentiment comparison for both stocks\n"
        "  (c) Strategic long-term outlook for both stocks\n\n"
        "Now write a FINAL SELL DECISION memo (250 words) structured as:\n\n"
        "  RECOMMENDATION: Sell [OGDC or LUCK]\n\n"
        "  HOW MANY SHARES TO SELL:\n"
        "    - Current price of [chosen stock]: Rs X\n"
        "    - Shares needed to raise PKR 50,000: ceil(50,000 / price) = N shares\n"
        "    - Estimated proceeds: N × Rs X = Rs Y\n"
        "    - Shares remaining after sale: 5,000 - N = M shares\n"
        "    - Note: Subtract approx 0.2% brokerage + 0.1% FED tax from proceeds\n\n"
        "  WHY SELL THIS ONE (not the other):\n"
        "    - Reason 1: (quantitative — P/E, price trend, dividend yield)\n"
        "    - Reason 2: (sentiment — news momentum)\n"
        "    - Reason 3: (strategic — sector outlook, opportunity cost)\n\n"
        "  WHAT YOU ARE KEEPING AND WHY:\n"
        "    - Briefly explain why the other stock is worth holding.\n\n"
        "  ONE RISK TO WATCH:\n"
        "    - Name one Pakistan-specific risk that could affect the stock you keep.\n\n"
        "Write in plain English that a final-year BBA student at IBA Karachi can "
        "understand and immediately act on."
    ),
    expected_output=(
        "A 250-word structured sell decision memo with:\n"
        "- Clear recommendation (SELL OGDC or SELL LUCK)\n"
        "- Exact share count and PKR calculation\n"
        "- Three reasons for the choice\n"
        "- Brief rationale for keeping the other stock\n"
        "- One Pakistan-specific risk to monitor"
    ),
    agent=portfolio_advisor,
    context=[task_quant, task_sentiment, task_strategy],  # reads ALL previous outputs
)


# ============================================================
# STEP 5 — CREW
# Now runs 4 tasks in sequence:
#   1. psx_analyst   → prices + metrics for OGDC & LUCK
#   2. news_analyst  → sentiment for OGDC & LUCK
#   3. strategist    → long-term outlook comparison
#   4. portfolio_advisor → final sell decision  ← NEW
# ============================================================

crew = Crew(
    agents=[psx_analyst, news_analyst, strategist, portfolio_advisor],
    tasks=[task_quant, task_sentiment, task_strategy, task_sell_decision],
    process=Process.sequential,
    verbose=True,
)


# ============================================================
# STEP 6 — RUN IT
# The inputs now include BOTH companies being compared.
# The portfolio_advisor will answer the sell decision question.
# ============================================================

if __name__ == "__main__":
    result = crew.kickoff(
        inputs={
            # Primary comparison pair
            "company_a" : "Oil & Gas Development Company",
            "symbol_a"  : "OGDC",
            "company_b" : "Lucky Cement",
            "symbol_b"  : "LUCK",

            # Portfolio & cash need
            "shares_held"   : 5000,
            "cash_needed_pkr": 50000,
        }
    )

    print("\n")
    print("=" * 65)
    print("   SELL DECISION: OGDC vs LUCK — PKR 50,000 CASH NEED")
    print("=" * 65)
    print(result)
    print("=" * 65)