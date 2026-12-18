"""Получение дневных продаж из исходного файла UCI."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import pandas as pd

def prepare(path=None):
    if path is None:
        url = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'
        with urlopen(url, timeout=180) as response:
            path = BytesIO(ZipFile(BytesIO(response.read())).read('Online Retail.xlsx'))
    df = pd.read_excel(path, dtype={'StockCode':str, 'InvoiceNo':str})
    df['date'] = pd.to_datetime(df.InvoiceDate).dt.normalize()
    # Оставляю обычные коды товаров, исключаю доставку и служебные операции.
    keep = (df.StockCode.str.fullmatch(r'[0-9]{5}[A-Za-z]*', na=False)
            & ~df.InvoiceNo.str.startswith('C', na=True)
            & (df.Quantity > 0) & (df.UnitPrice > 0)
            & df.date.between('2010-12-01', '2011-12-08'))
    daily = df[keep].groupby(['date','StockCode']).Quantity.sum()
    daily.to_csv(Path(__file__).with_name('daily.csv.gz'), compression='gzip')
    print(len(df), 'строк до очистки,', keep.sum(), 'после')

if __name__ == '__main__':
    prepare()
