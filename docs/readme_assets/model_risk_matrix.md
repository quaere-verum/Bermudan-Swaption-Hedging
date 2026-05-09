| case                      | label                          | inner_model    | outer_model   |   n_seeds |   median_es95_loss_mm |   p10_es95_loss_mm |   p90_es95_loss_mm |   median_rmse_mm |
|:--------------------------|:-------------------------------|:---------------|:--------------|----------:|----------------------:|-------------------:|-------------------:|-----------------:|
| hw_inner_hw_outer         | HW inner / HW outer            | HW 1F          | HW 1F         |         1 |                  7.7  |               7.7  |               7.7  |             3.09 |
| hw_inner_smbm_outer       | HW inner / SMBM outer          | HW 1F          | SMBM          |         1 |                 19.98 |              19.98 |              19.98 |             5.76 |
| high_vol_inner_smbm_outer | High-vol HW inner / SMBM outer | High-vol HW 1F | SMBM          |         1 |                 26.06 |              26.06 |              26.06 |             7.81 |
