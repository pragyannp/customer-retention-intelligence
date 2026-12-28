# The data

**No row of any original file is in this repository**, only totals, results and pictures. Three of the four sources can be downloaded, and one can't.

| Folder | Files | Where they come from |
|---|---|---|
| `telephone` | `Client.csv`, `Record.csv` | 100,000 customers of an American mobile telephone company, about 2001. My copy comes from the course GCI World of the University of Tokyo, and may not be passed on. It looks like the table of the churn tournament that the Teradata Center at Duke University once held (100,000 customers, at least six months of contract), but I couldn't confirm this, nor its licence, so I don't link to a copy |
| `airline` | `Customer Loyalty History.csv`, `Customer Flight Activity.csv` | *Airline Loyalty Program*, 16,737 members of the invented Northern Lights Air, [Maven Analytics](https://mavenanalytics.io/data-playground). Its publisher says that it is fictitious |
| `campaign` | `churn-uplift.pq` | *churn-uplift-mlg*, [OpenML 45580](https://www.openml.org/d/45580), by the Machine Learning Group of the Université Libre de Bruxelles with a Belgian telephone company. Licence CC BY-NC-ND 4.0: with the names of the authors, not for business, and not in a changed form |
| `shop` | `h.csv` | *MineThatData E-Mail Analytics and Data Mining Challenge*, by [Kevin Hillstrom](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) (2008). 64,000 customers of a clothing shop |

Put each folder into `data/raw/`, or leave the files where they are and tell the program where that is:

    set RETENTION_TELEPHONE=C:\path\to\the\folder          (Windows)
    export RETENTION_TELEPHONE=/path/to/the/folder         (Linux, macOS)

The others are called `RETENTION_AIRLINE`, `RETENTION_CAMPAIGN` and `RETENTION_SHOP`. Nothing is copied or imported: DuckDB reads the files where they lie.

## What has to be known about it

| Point | What it means here |
|---|---|
| Half of the telephone customers have left | The sample was built like this. In the world it was about 2% a month, and this number is assumed. Every chance is translated back (notebook 2b) |
| One photograph | Everybody is seen in one month. There are no seasons, and nobody can say how fast the model ages |
| Ethnic group, marital status, children | They are in the file, and they are never read. The first eval checks it |
| The promotion of the airline | Everybody who joined from February to April 2018 got it, and nobody else. It is no experiment (notebook 3) |
| The columns of the campaign have no names | The publisher has turned them into 160 components and 18 factors, for privacy. So the machine can't say there *what* it looks at |
| The women's and the men's e-mail | Two experiments with the same control group. They are analysed one at a time |

The tests need none of this. They build a small invented world of their own (`tests/small_data.py`), with the same files and columns, in which the true hazards and effects are known.
