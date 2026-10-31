# Data

The pipeline reads `data/payments_CLEANED.csv` (18 columns, one row per
digital-payment transaction).

## Where the data comes from

If this file is absent, `src/generate_data.py` creates it: a **synthetic**
dataset of Indian digital-payment transactions. It contains **no real customer
data**. The generator is calibrated so its failure patterns reproduce the ones
analysed in this project — ~82% success / ~14% failed / ~4% pending, UPI most
reliable and Net Banking least, PNB / Yes Bank / Bank of Baroda the worst banks,
an evening-peak failure spike, and high-value payments failing roughly twice as
often. This keeps the whole project reproducible from one command, with no
external download.

**Using your own data instead:** drop a CSV named `payments_CLEANED.csv` with
the same columns into this folder. `src/data_prep.py` picks it up automatically
in preference to generating one.

## Schema

| Column | Type | Notes |
|---|---|---|
| Transaction_ID | str | unique id (not used for modelling) |
| Transaction_Date | date | YYYY-MM-DD |
| Transaction_Time | time | HH:MM:SS |
| Customer_ID | str | not used for modelling |
| Transaction_Amount | float | INR |
| Payment_Method | cat | UPI, Credit Card, Debit Card, Net Banking, Wallet |
| Bank_Name | cat | HDFC, ICICI, SBI, Axis, Kotak, PNB, Yes Bank, Bank Of Baroda |
| Payment_Gateway | cat | Razorpay, Paytm, PayU, CCAvenue, BillDesk |
| Transaction_Status | cat | Success, Failed, Pending — **label source** |
| Failure_Reason | cat | populated only when Failed — **leakage, dropped** |
| Device_Type | cat | Mobile, Desktop, Tablet |
| Location | cat | city |
| Processing_Time | float | seconds — known only post-hoc, **leakage, dropped** |
| Merchant_Category | cat | Shopping, Food Delivery, ... |
| Network_Type | cat | 3G, 4G, 5G, Wi-Fi |
| Hour | int | 0-23 |
| Day_Of_Week | cat | Monday ... Sunday |
| Amount_Band | cat | Low / Medium / High / Very High |
