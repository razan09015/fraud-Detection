# Sentinel — Fraud Intelligence Demo

A polished Python dashboard for exploring a transparent, rules-based
fraud-detection demonstration. It creates fictional transaction data
automatically, so no external dataset or API key is needed.

## Run on Windows

1. Install Python 3.10 or later.
2. In PowerShell, switch to this project folder first. This prevents Python from
   starting a different project's `app.py`:

   ```powershell
   Set-Location "C:\Users\ACER\OneDrive\Desktop\codetime"
   ```
3. Install the dependencies:

   ```powershell
   py -m pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```powershell
   py -m streamlit run app.py
   ```

   Or use the full path if your terminal is in another folder:

   ```powershell
   py -m streamlit run "C:\Users\ACER\OneDrive\Desktop\codetime\app.py"
   ```

Streamlit opens the dashboard in your browser. To stop it, press `Ctrl+C` in
PowerShell. The project pins a light application theme for consistent, readable
form labels and controls; restart Streamlit after changing `.streamlit/config.toml`.

## What is included

- **Overview:** activity charts, risk distribution, key metrics, a priority
  review queue, top risk signals, and label-based evaluation metrics.
- **Transaction explorer:** searchable and filterable transaction ledger,
  explainable signals, adjustable time window, and CSV export.
- **Case management:** assign an analyst, record a decision and investigation
  notes, and review the in-session audit trail.
- **Risk assessment:** assess a transaction using account baseline, device,
  velocity, location, merchant, and failed-attempt signals.
- **Data & controls:** import validated transaction CSVs, download a schema
  template, and tune monitor/review thresholds.
- **Worldwide currencies:** choose among supported active ISO currencies,
  convert dashboard amounts using daily FX rates, and score transactions using
  their USD-equivalent amounts. Currencies without a live quote can use an
  explicitly entered manual rate.
- **Demo data:** reproducibly generated fictional transactions.

## Importing your own CSV

Open **Data & controls** and upload a CSV. `amount` is required. Optional
columns include `transaction_id`, `time`, `merchant`, `category`, `location`,
`channel`, `currency`, `account_age_days`, `txns_last_hour`,
`distance_from_home_km`, `card_present`, `failed_attempts_24h`, `new_device`,
`avg_transaction_amount`, `merchant_risk`, and `actual_fraud`. Download the
provided template for an example. If `currency` is omitted, amounts are assumed
to be USD. Files may be up to 500 MB and 50,000 rows; processing large files
requires enough available memory. The app validates rows and shows an error
instead of silently accepting malformed amounts, timestamps, currency codes,
IDs, or labels.

Exchange rates are retrieved from [open.er-api.com](https://open.er-api.com/)
and cached for one hour. If the feed is unavailable, the dashboard remains
usable in USD and clearly reports that currency conversion is unavailable.
For an active currency without a live quote, use **Add a manual FX rate** in
the sidebar; the app never guesses a missing rate. Transaction amounts are
never sent to the rate provider.

Case notes and uploaded data are stored only in the current Streamlit session;
they are not saved to a database or shared between users.

## Important

This is an educational UI and rules-engine demo, not a trained fraud model or a
production financial control. Its simulated labels and scores are illustrative.
Do not use it to make real payment decisions. Validation metrics are computed
only when labels are present and are not evidence of production performance.
Production use requires validated data, model governance, security and privacy
controls, access management, durable case storage, and monitoring.
