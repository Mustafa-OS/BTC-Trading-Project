# Bitcoin Options Trading & Risk Platform

A trading dashboard for Bitcoin options on Deribit. It prices options off a live volatility smile, shows where the portfolio is exposed, and runs a bot that hedges that exposure on its own.

**[Try the browser version](https://mustafa-os.github.io/BTC-Trading-Project/)** (no keys needed) · Python · NumPy · SciPy · Flask · WebSockets · Deribit API

![Risk tab: per-position Greeks and scenario analysis across spot bumps](docs/img/risk-scenarios.png)

*The Risk tab: how each position's value and risk would change if Bitcoin moved by up to ±10% (running on a Deribit test account).*

## What it does

- Fits an SVI volatility smile to Deribit's option prices as they stream in, then prices any option from it.
- Shows the portfolio's Greeks (delta, gamma, vega, theta) for each position and in total, and what would happen if Bitcoin moved up to 10% either way.
- Runs a delta hedger in the background that trades the BTC perpetual to keep the portfolio neutral, tightening its trigger when gamma is high and delta is moving fast.
- Has a backtester that replays historical prices to test hedging rules, with P&L, Sharpe ratio, drawdown and trading costs.
- Rebuilds account equity from every trade, settlement and funding payment, and checks it against Deribit's own figure.

## How it works

An option's price depends on how much traders expect Bitcoin to swing (implied volatility). That expectation differs at every strike, and plotted out it forms the volatility smile. The platform:

1. Reads live prices for every Bitcoin option and future from Deribit.
2. Fits a smooth smile through them (the SVI model), so any option can be priced consistently.
3. Works out how the portfolio would gain or lose as Bitcoin's price, volatility or time changes.
4. Hedges automatically: when the portfolio leans too far one way, it places a trade the other way.

The eight tabs, the hedger in action, the models, the maths and the browser-only version are in [docs/DETAILS.md](docs/DETAILS.md).

## Run it

```bash
pip install -r requirements.txt
python3 svi_ui.py
```

Open http://localhost:5050 and sign in with your own Deribit API keys; nothing is hardcoded. Create one on [Deribit Testnet](https://test.deribit.com/account/BTC/api) (recommended) or [Deribit Production](https://www.deribit.com/account/BTC/api) and pick the matching network on the login page. Keys are checked against Deribit, held in process memory for the session only, and never written to disk.

The Hedge and Auto Hedge tabs place real orders on whichever network you sign in to, so use a testnet account unless you mean it.

## About

Personal project, built March–April 2026 to learn how options market-makers work: fitting volatility surfaces, Greeks under Bitcoin's inverse-contract conventions, and what delta hedging involves in practice.

---

<sub>Built by <b>Mustafa Suleman</b>, MEng Design Engineering, Imperial College London · <a href="https://github.com/Mustafa-OS">More projects</a> · <a href="https://www.linkedin.com/in/mustafaosuleman/">LinkedIn</a></sub>
