import pandas as pd, numpy as np, statsmodels.api as sm, matplotlib.pyplot as plt
from colorama import Fore, Style, init
init(autoreset=True)

# DATA
# Downloaded from http://people.duke.edu/~dah7/DataLibrary/TF-Fac.xls

fh = pd.read_excel("data/raw/TF-Fac.xls", skiprows=14)
fh = fh.drop(columns=['Unnamed: 6', 'Unnamed: 7'])
fh['Date'] = pd.to_datetime(fh['yyyymm'], format='%Y%m')
fh = fh.set_index('Date')
fh = fh.drop(columns=['yyyymm'])
fh = fh / 100
print(Fore.GREEN + "Data loading and cleaning completed")
#print(Fore.YELLOW + "Summary statistics \n\n" , fh.describe())

# CREATING SYNTHETIC HF RETURNS DATA
np.random.seed(42)
fh['HF_Return'] = (
    0.4 * fh['PTFSSTK'] +   # equity trend
    0.25 * fh['PTFSBD'] +   # bond trend
    0.15 * fh['PTFSFX'] +   # FX trend
    0.10 * fh['PTFSCOM'] +  # commodity trend
    0.10 * fh['PTFSIR'] +   # rates trend
    np.random.normal(0, 0.01, len(fh))  # idiosyncratic noise
)
print(Fore.GREEN + "Synthetic hedge fund returns created")
print(fh[['HF_Return']].head())

# REGRESSIONS
X = fh[['PTFSSTK', 'PTFSBD', 'PTFSFX', 'PTFSCOM', 'PTFSIR']]
X= sm.add_constant(X)
y = fh['HF_Return']
model = sm.OLS(y, X).fit()
print(Fore.GREEN + "Regression completed")
print(model.summary())

# PERISISTENCE TEST

window = 36
import numpy as np

rolling_alpha = []
rolling_r2 = []
rolling_dates = []
for i in range(window, len(fh)):
    fh_window = fh.iloc[i-window:i]
    X = fh_window[['PTFSSTK', 'PTFSBD', 'PTFSFX', 'PTFSCOM', 'PTFSIR']]
    X = sm.add_constant(X)
    y = fh_window['HF_Return']
    model = sm.OLS(y, X).fit()
    rolling_alpha.append(model.params['const'])
    rolling_dates.append(fh_window.index[-1])
    rolling_r2.append(model.rsquared)

rolling_alpha = pd.Series(rolling_alpha, index=rolling_dates)
rolling_r2 = pd.Series(rolling_r2, index=rolling_dates)

print(Fore.GREEN + "Rolling alpha calculation completed")
print(rolling_alpha.head())
print(rolling_alpha.describe())
import matplotlib.pyplot as plt

plt.figure()
rolling_alpha.plot(title="Rolling 36-Month Alpha")
plt.axhline(0)
plt.show()

plt.figure()
rolling_r2.plot(title="Rolling 36-Month R-squared")
plt.show()
