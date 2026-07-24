# Data

## GLB.Ts+dSST.csv

NASA GISTEMP v4 combined land–ocean global mean temperature anomalies.

- **Source:** NASA Goddard Institute for Space Studies, <https://data.giss.nasa.gov/gistemp/>
- **Direct link:** <https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv>
- **Units:** °C anomaly relative to the 1951–1980 base period
- **Vintage committed here:** January 1880 – June 2026
- **Interior gaps:** none

### Format notes

The file carries a descriptive title line above the true column header, so it is
read with `skiprows=1`. Months not yet reported are encoded as `***` rather than
empty fields, so monthly columns are coerced with `pd.to_numeric(errors="coerce")`.
Data is distributed in wide form, one row per year with twelve monthly columns,
and is reshaped to a datetime-indexed series in `src/data_prep.py`.

Columns beyond the twelve months (`J-D`, `D-N`, `DJF`, `MAM`, `JJA`, `SON`) are
seasonal and annual aggregates and are not used.

### Refreshing

GISTEMP is updated monthly and revised as station records improve. Replacing this
file with a newer download will shift reported values slightly, particularly over
the most recent test period, and will lengthen the held-out window. Note the
retrieval date if you do.
