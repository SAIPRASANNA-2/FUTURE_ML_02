# Ticket Classifier — Super Simple Version

No virtual environment. No spaCy. Just 1 file to run.

## How to run (3 steps)

1. Open this folder in VS Code.
2. Open a terminal in VS Code (Terminal → New Terminal) and run:
   ```
   pip install -r requirements.txt
   ```
3. Run the program:
   ```
   python ticket_classifier.py
   ```

That's it! The first time you run it, it will:
- Create a sample dataset automatically (`data/tickets.csv`)
- Train two models (category + priority)
- Show you accuracy results
- Save the trained models (`models/` folder)
- Then let you type a ticket and see the prediction live

Every time after that, it will skip straight to predictions (faster),
using the saved models. To retrain from scratch, just delete the
`models` folder.

## Example

```
Ticket text: My internet keeps disconnecting, please fix ASAP
   → Category: Technical
   → Priority: High
```

Type `quit` to exit.

## If something goes wrong

- **"pip not recognized"** → Try `python -m pip install -r requirements.txt` instead.
- **"No module named pandas"** (or sklearn/joblib) → Run `pip install -r requirements.txt` again.
- **Want to use your own real tickets?** Replace `data/tickets.csv` with your
  own file (same column names: `ticket_text,category,priority`), delete the
  `models` folder, and run the script again.

## Folder Structure
```
ticket_classifier_simple/
├── ticket_classifier.py   ← the only file you run
├── requirements.txt
├── data/                  ← auto-created
└── models/                ← auto-created
```
