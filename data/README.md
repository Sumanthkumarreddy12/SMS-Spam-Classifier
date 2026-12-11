# Dataset

**SMS Spam Collection** – UCI Machine Learning Repository
Page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CC84 — licence: Creative Commons Attribution 4.0 (CC BY 4.0).

## How to get it (Windows)
1. Open the page above and click **DOWNLOAD** (file `sms+spam+collection.zip`, about 200 KB).
2. In File Explorer, right-click the zip → **Extract All…**
3. Copy the file named **`SMSSpamCollection`** (no extension) into this `data/` folder.

Or in PowerShell from the project folder:
```powershell
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip" -OutFile "data\sms.zip"
Expand-Archive -Path "data\sms.zip" -DestinationPath "data" -Force
Get-ChildItem data
```

## Format
No header. Each line: `label<TAB>message`, label is `ham` or `spam`.
`src/data_loader.py` reads it line by line, splitting on the first tab only.

Because the licence is CC BY 4.0, committing `SMSSpamCollection` to GitHub is allowed
as long as the citation above is kept. `data/spam.csv` (a CSV copy found on other websites) is
also readable by the loader as a fallback, but it is not the official file and is git-ignored.
