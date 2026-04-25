# multi-agent-AI-system-that-tells-you-WHICH-stock-to-sell-on-the-KSE
🤖 I built a multi-agent AI system that tells you WHICH stock to sell on the KSE — and exactly how many shares.

Here's the problem it solves:

You hold 5,000 shares of OGDC and 5,000 shares of LUCK.
You urgently need PKR 50,000 in cash.
Which do you sell?

Most retail investors guess. This system doesn't.

━━━━━━━━━━━━━━━━━━━━
🧠 HOW IT WORKS — 4 AI AGENTS IN SEQUENCE
━━━━━━━━━━━━━━━━━━━━

📊 Agent 1 — KSE Quantitative Analyst
Scrapes live prices from dps.psx.com.pk for both stocks simultaneously. Pulls SBP policy rate and World Bank CPI data. Calculates exactly how many shares you'd need to sell from each stock to hit PKR 50,000.

📰 Agent 2 — News & Sentiment Analyst
Fetches recent headlines from Business Recorder and Dawn for both OGDC and Lucky Cement. Classifies each as Positive, Negative, or Neutral. Computes a sentiment score for each company and flags Pakistan-specific risks: circular debt, gas pricing, IMF tranches, PSDP spending.

🧭 Agent 3 — Investment Strategist
Synthesises the numbers + sentiment into a comparative long-term outlook. Oil & Gas vs Cement — which sector has better tailwinds right now given SBP rate direction and PKR stability?

💼 Agent 4 — Portfolio Sell Advisor
Outputs a structured 250-word memo:
→ RECOMMENDATION: Sell OGDC or LUCK
→ Exact share count + PKR calculation
→ Brokerage + FED tax deduction included
→ 3 reasons for the decision
→ Why you're keeping the other stock
→ 1 Pakistan-specific risk to monitor

━━━━━━━━━━━━━━━━━━━━
🛠️ TECH STACK
━━━━━━━━━━━━━━━━━━━━

• Framework: CrewAI (sequential multi-agent pipeline)
• LLM: Qwen 2.5 7B running locally via Ollama (zero API cost)
• Data: PSX Data Portal scraper, World Bank API, SBP website, Business Recorder
• Language: Python
• Runs 100% on your local machine

━━━━━━━━━━━━━━━━━━━━
💡 KEY ENGINEERING LESSONS
━━━━━━━━━━━━━━━━━━━━

1️⃣ Don't re-fetch what's already in context. My first version had the final agent re-scraping stock prices that were already passed through task context. One wasted scrape + one wasted LLM inference pass. Fix: tools=[] for the advisor agent.

2️⃣ Tickers ≠ company names for news search. Searching 'LUCK' on Business Recorder returns nothing. Searching 'Lucky Cement' returns everything. Added a ticker-to-full-name lookup dict inside the news tool so this resolves automatically.

3️⃣ Tell the LLM explicitly what NOT to do. Added "Do NOT fetch stock prices again" to the advisor's task description. Small prompt change, measurable speed improvement.

━━━━━━━━━━━━━━━━━━━━
📚 CONTEXT
━━━━━━━━━━━━━━━━━━━━

The goal: make AI finance tools that actually understand circular debt, SECP notices, IMF conditionality, and PKR depreciation — not just S&P 500 tickers.
