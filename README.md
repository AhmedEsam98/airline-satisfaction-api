# Airline Passenger Satisfaction Project

This project predicts airline passenger satisfaction using machine learning.

## Files
- `notebook.ipynb`: Data analysis and model training pipeline.
- `main.py`: FastAPI application for serving predictions.
- `utils.py`: Preprocessing utilities for the API.

## Usage
To run the API locally:
1. Install dependencies: `pip install -r requirements.txt`
2. Run the server: `uvicorn main:app --reload`