# ISM2411 Capstone — Small-Business Loan Portfolio Analysis

[![Capstone video](https://img.youtube.com/vi/WGqsalBiG2w/0.jpg)](https://www.youtube.com/watch?v=WGqsalBiG2w)

Which small-business loans pay off, and which ones blow up? An analysis of 5,000 loans at a Florida community bank. The bank is down $1.13M on $503.6M lent, and the losses trace to borrowers scoring below 700 and to restaurants.

## How to run it
1. Install Python 3.10 or newer, then the packages: `pip install pandas matplotlib seaborn`
2. Download this repo (green **Code** button → **Download ZIP**, then unzip it) and open a terminal in the unzipped folder.
3. Run: `python capstone/capstone_christian_collado.py` (on a Mac you may need `python3`)
4. The script loads `data/capstone_finance.csv`, prints every cleaning step and each answer, saves 4 charts to `charts/`, and writes `data/clean_data.csv`. Close each chart window to continue to the next one.

## What's inside
- `capstone/capstone_christian_collado.py` — the full analysis: load, clean, 4 business questions, charts
- `capstone/Capstone_Report_Christian_Collado.pdf` — the 2-page written report
- `capstone/charts/` — one PNG per business question
- `capstone/data/` — the raw dataset and the cleaned output
- `capstone/requirements.txt` — the three packages (`pip install -r capstone/requirements.txt` also works)
