# Stock news sentiment tracker

`hello.py` fetches fresh Alpha Vantage news for five tracked tickers, scores relevant
article summaries with FinBERT, joins each day's scores to Yahoo Finance closing
prices, and stores the results in `sentiment_stock.db`. News dates use the UTC date
provided by Alpha Vantage. Only dates with an available closing price are saved.

## Run locally

1. Install Python 3.12 and run `python -m pip install -r requirements.txt`.
2. Put `ALPHA_VANTAGE_API_KEY=your_key` in an untracked `.env` file, or set the
   environment variable directly. The existing local `API_KEY` name also works.
3. Run `python hello.py`.

The tracked tickers are listed in `TICKERS` near the top of `hello.py`. Each run
makes one Alpha Vantage request per ticker. `sample_response.json` is a historical
sample only; the script never reads it.

## GitHub Actions setup

1. In the repository's **Settings → Secrets and variables → Actions**, add a
   repository secret named `ALPHA_VANTAGE_API_KEY` with the API key as its value.
2. Push `.github/workflows/daily_run.yml`, `requirements.txt`, and `hello.py` to
   the repository's default branch.
3. Open **Actions → Daily stock sentiment → Run workflow** to start one run.
4. Check the run's **Fetch news and update SQLite database** and **Verify database
   rows** logs. The first reports new rows; the second prints the latest ten rows.
   Check the bot's `Update daily stock sentiment database` commit to confirm the
   updated database was saved to the repository.

The workflow also runs daily at 23:30 UTC. It needs permission to write repository
contents so it can commit the updated SQLite database. Repository rules that block
bot pushes will also block this save step. Installing PyTorch and Transformers and
downloading FinBERT can make each fresh runner slow.
