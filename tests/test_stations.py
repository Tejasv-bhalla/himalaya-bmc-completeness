"""Station parsers on tiny hand-written samples of each provider format (not real data)."""

import gzip

from topic12.fetch_isc_phases import parse_file
from topic12.fetch_stations import parse_inventory

INV = """
<tr>
  <td >3</td>
  <td >Port Blair</td>
  <td >PBA</td>
  <td >Andaman &amp; Nicobar</td>
  <td >11.655773</td>
  <td >92.743936</td>
  <td >79</td>
  <td >22.04.1957</td>
  <td >31.01.2008</td>
  <td ><a href="x">View</a> </td>
</tr>
<tr>
  <td >19</td>
  <td >Dapo</td>
  <td >DPJO</td>
  <td >Arunachal Pradesh</td>
  <td >27.8992</td>
  <td >93.1</td>
  <td >400</td>
  <td >11-02-2024</td>
  <td >11-02-2024</td>
  <td ><a href="x">View</a> </td>
</tr>
"""

ISF = """DATA_TYPE EVENT ISF2.1
2005/03/01 10:16:45.31   1.46 0.809  29.6931   80.8201  13.3 11.03  29  10.0f        11    7 187   0.54  73.59 m i ke ISC         301250036
 (#PRIME)

PTH     0.54 255.0 Pg       10:16:55.6    -0.4                           T__                        _e               68759494 ISC   IR       -- NDI   NDI   S?? ??? _  29.5857   80.2040  1590.6    0.0
WRA    71.36 127.0 P        10:28:05.609  -0.1 319.9         6.00        T__  13.8       0.4  0.61  __ mb     3.7    66466451 ISC   IR       --             ??? ??? _ -19.9426  134.3390   419.0    0.0
"""


def test_inventory_parse_both_date_formats():
    d = parse_inventory(INV)
    assert list(d["code"]) == ["PBA", "DPJO"]
    assert d.loc[0, "state"] == "Andaman & Nicobar"
    assert d.loc[0, "installed"].year == 1957 and d.loc[1, "installed"].year == 2024
    assert (d["qc_flags"] == "").all()


def test_isf_phase_parse_keeps_only_ndi(tmp_path):
    p = tmp_path / "2005_03.html.gz"
    p.write_bytes(gzip.compress(ISF.encode()))
    rows = parse_file(p)
    assert len(rows) == 1
    r = rows[0]
    assert r["sta"] == "PTH" and r["origin_id"] == "301250036" and r["origin_author"] == "ISC"
    assert float(r["lat"]) == 29.5857 and float(r["lon"]) == 80.2040
