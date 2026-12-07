# E-commerce Funnel & Checkout Friction

Find where shopping sessions drop out and benchmark whether first-view information can identify purchase propensity.

**Status:** Reproducible portfolio demonstration with measured benchmark results; not a production system.

## What the evaluation showed

In **326,290** held-out view sessions, 5,914 had a matching subsequent cart and 1,861 reached the sequential transaction stage. The first-view model increased average precision from **0.0067** overall prevalence to **0.0159**, only slightly above item history (**0.0155**) and with a slightly worse Brier score than item history. The evidence does not justify deploying the more complex score.


[Verified evaluation output](outputs/report.json) · [Interactive decision dashboard](site/index.html)

Inspect losses by UTC daypart, prioritize event instrumentation before diagnosing causality, and use average precision and Brier against stable baselines before deploying automated targeting.

## Reproduce

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python funnel.py
python -m pytest -q
python refresh_dashboard.py
python -m http.server 8000 --directory site
```

Open http://localhost:8000. The first pipeline run downloads original data to an ignored local cache. Set `PORTFOLIO_DATA_DIR` to reuse a local source cache. The output records the archive hash and ingestion URL; data files and customer identifiers are not published. To deploy the report container, run `docker build -t ds-11 .` and `docker run --rm -p 127.0.0.1:8000:8000 ds-11`.

## Source and benchmark

- [Original data publisher and terms](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset). Data are independently governed by the publisher's terms; no raw source data are redistributed here.
- Sessionize with a 30-minute inactivity threshold; require sequential same-item view/cart/transaction. Report the direct purchase-after-view count separately. Predict any same-item purchase-after-view in an observed session from the first recorded product view using cyclic UTC calendar and historical item rates. Compare against overall and item-history baselines on the final 28-day window; rate estimation, calibration-model fit and holdout windows are disjoint.

## Limits and monitoring

Only product view, cart and transaction events are logged. No landing-page, checkout-start, device, traffic-source or revenue fields exist. The measured cart-to-transaction gap is not proof of checkout UI friction; hypothesis tests require new instrumentation or a randomized change.

- event schema, duplicates and treatment of equal timestamps
- weekly UTC daypart coverage and authenticated user share if available
- watch experiment and instrumentation changes before attributing checkout friction
