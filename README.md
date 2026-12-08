# Insurance Charges API

Send in a person's details, get back a predicted yearly medical insurance charge.

A random forest model trained on the Kaggle medical insurance dataset, wrapped in a FastAPI service and packed into a Docker container so it runs the same on any machine.

This repo is where I took a trained model and made it something you can actually call.

## Try it in 2 commands

You only need Docker installed.

```bash
docker build -t insurance-api .
docker run -p 8000:8000 insurance-api
```

Then open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). FastAPI generates a test page where you can fill in a form and hit Execute, no extra tools needed.

## Example

Request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 30,
    "sex": "male",
    "bmi": 20,
    "children": 0,
    "smoker": "yes",
    "region": "southwest"
  }'
```

Response:

```json
{"predicted_charges": 16873.25}
```

Same person, but `"smoker": "no"`, and the prediction drops to about 4590. Smoking is the single biggest driver of charges in this dataset, and the model picked that up.

## Inputs

| Field | Allowed values |
|---|---|
| `age` | whole number, 18 to 65 |
| `sex` | `male` or `female` |
| `bmi` | number, above 15 and below 80 |
| `children` | whole number, 0 to 10 |
| `smoker` | `yes` or `no` |
| `region` | `southwest`, `southeast`, `northwest`, `northeast` |

## Input handling

I added this after catching a real bug. While testing, I typed `"Male"` with a capital M. The model never saw that spelling in training, and instead of crashing, the encoder quietly treated it as an unknown category and returned a slightly wrong number with only a warning. A silent wrong answer is worse than an error. Because the encoder uses `drop="first"` together with `handle_unknown="ignore"`, an unknown value is encoded exactly like the dropped baseline category. So `"Male"` was really being treated as `female`. The same problem is far worse for `smoker`: `"Yes"` would be treated as `no`. For the example person above, that means about 4590 instead of 16873, with only a warning and no error.

So the API now does two things before the model sees anything:

1. **Cleans text.** `"Male"`, `" YES "` and `"SouthWest"` all get stripped and lowercased.
2. **Rejects anything else.** A typo like `"southwst"` or an age of 500 gets a `422` response that lists what is allowed. The bounds sit just outside the range the model was trained on, because predictions beyond that range would be guesses.

## The model

The whole thing is one scikit-learn `Pipeline`: a `ColumnTransformer` that one-hot encodes the categorical columns, feeding into a depth-limited `RandomForestRegressor` (`max_depth=6`).

Keeping preprocessing and model in a single object means the API can't apply different encoding than training did. I save the fitted pipeline with joblib and load it once when the server starts.

| Model | Test R2 |
|---|---|
| Linear regression | about 0.81 |
| Random forest (depth-limited) | about 0.90 |

The forest also held up in 5-fold cross validation, with a mean R2 of about 0.86.

## Running without Docker

```bash
python3 -m venv api-env
source api-env/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Python 3.12. Package versions in `requirements.txt` are pinned on purpose, in particular scikit-learn 1.9.1. A joblib file saved with one scikit-learn version can break or misbehave on another, so the container installs the exact versions the model was trained with.

## Project layout

```
main.py                  FastAPI app, input validation, /predict endpoint
insurance_model.joblib   fitted pipeline
requirements.txt         pinned dependencies
Dockerfile               builds the container
notebooks/               training notebook
```

## Limits

This is a learning project built on a small public dataset. It is not a pricing tool and should not be used to make real insurance decisions. The model only knows the six inputs above, and it can only be as good as the data it saw.

## Author

Arkali Baig, [@arkalibaig](https://github.com/arkalibaig)
