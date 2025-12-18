import pandas as pd
import datetime as dt
from dataset import StockDataSet
from backtester import BackTester
from holiday_calendar import Calendar

def generate_rebalance_schedule(tickers: list[str], start_date: dt.date, end_date: dt.date, freq: str, holiday_cal: Calendar, type: str) -> dict[dt.date, dict]:
    # The last date in the schedule is the end date of backtest. Weights/shares on the end date will not be used.
    dates = pd.date_range(start=start_date, end=end_date, freq=freq).date
    nticker = len(tickers)
    if type == 'equal_weight':
        schedule = {holiday_cal.roll_to_business_day(d, roll='backward'): {ticker: 1/nticker for ticker in tickers} for d in dates}
    elif type == 'equal_share':
        schedule = {holiday_cal.roll_to_business_day(d, roll='backward'): {ticker: 1 for ticker in tickers} for d in dates}
    else:
        raise ValueError(f"{type} not supported. Type must be either 'equal_weight' or 'equal_share'.")
    
    return schedule

if __name__ == '__main__':
    # Set chunk_size to 252 for illustration.
    dataset = StockDataSet('Data.csv', chunk_size=252)
    
    backtester = BackTester(dataset)
    tickers = ['AAPL', 'MSFT', 'GOOG', 'AMZN', 'NVDA', 'META', 'TSLA']
    start_date = dt.date(2022, 12, 31)
    end_date = dt.date(2023, 12, 31)

    es_rebalance_schedule = generate_rebalance_schedule(tickers, start_date, end_date, end_date-start_date, dataset.calendar, 'equal_share')
    results = backtester.calc_return(es_rebalance_schedule, use_share_position=True)
    print(f'''Equal Share Portfolio Results:\n
          Total Annualized Return: {results['Total Annualized Return']}\n
          Total Daily Return: {results["Total Daily Return"]}\n
          Daily Correlation: {results["Daily Correlation"]}\n''')

    ew_rebalance_schedule = generate_rebalance_schedule(tickers, start_date, end_date, end_date-start_date, dataset.calendar, 'equal_weight')
    results = backtester.calc_return(ew_rebalance_schedule)
    print(f'''Equal Weight Portfolio Results:\n
          Total Annualized Return: {results['Total Annualized Return']}\n
          Total Daily Return: {results["Total Daily Return"]}\n
          Daily Correlation: {results["Daily Correlation"]}\n''')
    
    ew_rebalance_schedule = generate_rebalance_schedule(tickers, start_date, end_date, freq='ME', holiday_cal=dataset.calendar, type='equal_weight')
    results = backtester.calc_return(ew_rebalance_schedule)
    print(f'''Monthly Rebalanced Equal Weight Portfolio Results:\n
          Total Annualized Return: {results['Total Annualized Return']}\n
          Total Daily Return: {results["Total Daily Return"]}\n
          Daily Correlation: {results["Daily Correlation"]}\n''')