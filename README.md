# Big Mart Sales Prediction

Predicts sales for a product in a store from item and outlet attributes.

## Highlights

- Inputs: item weight, fat content, visibility, MRP, outlet age, outlet size, location tier and outlet type.
- Random forest regressor with RMSE, MAE and R2.
- Compares a small grocery item with a premium item in a large tier-1 supermarket.
- Synthetic dataset of 2,600 item-outlet rows keeps the demo self-contained.

## Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## How it works

`make_dataset()` models sales from price, weight, visibility, store age and store tier, scaled by outlet type, plus noise. The forest learns the non-linear interactions and reports test error.

For the real dataset, replace the generator with the Big Mart Sales CSV, encode categorical columns as integers with the same meaning and keep the feature order. Validate on a time or store split for realistic error estimates.

## Structure

```
main.py     data generation, training, evaluation, predictions
requirements.txt
```

## License

MIT
