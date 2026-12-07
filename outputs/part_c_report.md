
# Part C - Segments, Spend Model and Revenue at Risk

## 1. K-means clustering

K-means was tested for K values from 2 to 8 using StandardScaler,
n_init=10 and random_state=42.

 K  Inertia  Silhouette
 2 3728.219       0.420
 3 2812.958       0.346
 4 2193.933       0.340
 5 1781.092       0.343
 6 1502.476       0.344
 7 1292.830       0.364
 8 1191.417       0.336

The final choice was K=4. Inertia always decreases as K increases
because more clusters allow points to be closer to their centroids.
K=2 has the highest silhouette score here, but a single score does
not consider whether the resulting groups are useful for business
decisions. K=4 provides a useful balance between the elbow and
interpretable subscriber groups.

## 2. Segment profiles

 segment_id  size  mean_tenure  mean_weekly_hours  mean_monthly_recharge  churn_rate    segment_name                                    recommended_action
          0   593        23.58               7.08                 301.33       22.43   New & Growing Encourage engagement with suitable plans and add-ons.
          1   543        34.16              22.24                 559.73       13.44  Steady Viewers Maintain satisfaction with regular engagement offers.
          2   480        34.20              33.64                 942.32       10.62 Premium Viewers          Offer loyalty benefits and premium packages.
          3   784         6.32              14.85                 513.51       32.78 At-Risk Viewers       Provide retention offers and proactive support.

Cluster numbers are only labels. They do not represent an order
or ranking. The segment with the highest recharge is Premium, and
the segment with the highest churn rate is At-Risk.

New subscriber: tenure 4 months, 15 weekly hours and INR 520
monthly recharge.

Distances to centroids: [1.7083, 2.0937, 3.117, 0.1529]

Nearest cluster: 3
Nearest segment: At-Risk Viewers
kmeans.predict result: 3
Manual assignment agrees with predict: True

## 3. Collinearity and spend models

Correlation matrix:

                        hours_watched_per_week  hd_hours_per_week  sports_hours_per_week  channels_watched
hours_watched_per_week                   1.000              0.979                  0.947             0.938
hd_hours_per_week                        0.979              1.000                  0.927             0.921
sports_hours_per_week                    0.947              0.927                  1.000             0.891
channels_watched                         0.938              0.921                  0.891             1.000

Pairs with absolute correlation above 0.9:

- hours_watched_per_week and hd_hours_per_week: 0.979
- hours_watched_per_week and sports_hours_per_week: 0.947
- hours_watched_per_week and channels_watched: 0.938
- hd_hours_per_week and sports_hours_per_week: 0.927
- hd_hours_per_week and channels_watched: 0.921

Regression results:

            Model     Best Alpha  CV R2  Test R2     MAE    RMSE
Linear Regression Not applicable    NaN    0.993 20.1567 24.7015
            Ridge           0.01 0.9941    0.993 20.1564 24.7010
            Lasso            0.1 0.9941    0.993 20.1135 24.6488

Lasso coefficients:

monthly_recharge_inr      269.599989
tenure_months               0.000000
hours_watched_per_week     -0.000000
hd_hours_per_week          30.980261
sports_hours_per_week      23.867188
channels_watched            0.000000
support_calls_90d          -0.930926

Features with exactly zero coefficients: ['tenure_months', 'hours_watched_per_week', 'channels_watched']

Lasso can set coefficients to zero when correlated features contain
overlapping information. It may keep one feature and remove another
redundant feature, so the selected feature does not necessarily mean
the removed feature is unimportant.

## 4. Coefficient stability

Linear Regression population standard deviation: 1.9451

Ridge population standard deviation: 0.8955

Correlated features can make individual Linear Regression
coefficients unstable across samples. Ridge regularisation reduces
this variation, so individual coefficients should be interpreted
carefully when features are correlated.

## 5. Revenue at risk

Top 15 subscribers' revenue at risk sum: INR 8716.53

Actual churners among the top 15: 15

This list is built from test-set subscribers whose outcome is already
known, so it illustrates the method and is not a forward-looking evaluation.
